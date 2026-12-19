import json
import logging
import math
import os
import platform
import queue
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from threading import Thread, Event, Lock
from typing import List, Dict, Optional, Tuple, Any
import cv2
import numpy as np
import psutil
from mokap.core.cameras import CameraFactory, AbstractCamera, CAMERAS_COLOURS
from mokap.core.triggers import AbstractTrigger, CameraTrigger, RaspberryTrigger, ArduinoTrigger, FTDITrigger
from mokap.core.sync import PulseTracker, common_pulse
from mokap.core.writers import FrameWriter, ImageSequenceWriter, FFmpegWriter, prepare_frame
from mokap.mokap_io import load_config
from mokap.utils.system import setup_ulimit, safe_replace, exists_check, rm_if_empty

logger = logging.getLogger(__name__)

# Camera properties (defined in AbstractCamera) that can be broadcast to all cameras via the controller
BROADCAST_CAM_PROPS = {
    'exposure', 'gain', 'black_level', 'gamma', 'binning', 'binning_mode',
    'pixel_format', 'roi', 'hardware_triggered'
}


class CameraController:
    """
    An orchestrator for managing multiple cameras for high-speed, synchronized recording.
    It handles camera discovery, threading, recording state, and file output.

    Camera properties (exposure, gain, etc.) can be accessed directly on this class
    and will be broadcast to all cameras. For example:
        controller.exposure = 5000  # Sets exposure on all cameras
        controller.gain = 10.0      # Sets gain on all cameras
    """

    def __init__(self,
                 config: Optional[Dict] = None,
                 session_name: Optional[str] = None):

        # Configuration
        self.config = config if config else load_config('config.yaml')
        self._base_folder = Path(self.config.get('base_path', './MokapRecordings'))
        self._base_folder.mkdir(parents=True, exist_ok=True)

        # State management
        self._acquiring = Event()
        self._recording = Event()
        self._record_lock = Lock()
        self._threads: List[Thread] = []
        self._correction_threads: List[Thread] = []

        self._acquisition_start_ns: Optional[int] = None

        self._session_name = ""
        self.session_name = session_name  # use setter to initialize

        setup_ulimit()  # Linux only, does nothing on other platforms

        # internal value for the framerate used to broadcast to all cameras
        self._framerate = self.config.get('framerate', 60)

        # Hardware and cameras
        self.cameras: List[AbstractCamera] = []
        self.camera_colours: Dict[str, str] = {}
        self._camera_setting_overrides: Dict[str, Dict] = {}
        self.connect_cameras()

        # Setup hardware trigger (must be done after connecting cameras, in case one of them *is* the trigger)
        self._trigger_instance: Optional[AbstractTrigger] = None
        self._initialize_trigger()

        # Threading resources
        self.buffer_size = self.config.get('frame_buffer_size', 200)

        # shared state for the most recent frame protected by a lock
        self._latest_frames: List[Optional[Tuple[np.ndarray, Dict]]] = [None] * self.nb_cameras
        self._latest_frame_locks: List[Lock] = [Lock() for _ in self.cameras]
        self._last_arrivals_ns: List[int] = [0] * self.nb_cameras
        self._writer_queues: List[Queue] = [Queue(maxsize=self.buffer_size) for _ in self.cameras]

        # Keep track of writer instances and their parameters to build final metadata
        self._writers: List[Optional[FrameWriter]] = [None] * self.nb_cameras

        self._session_frame_counts: List[int] = [0] * self.nb_cameras
        self._session_encoding_params: List[Dict] = [{} for _ in self.cameras]

        # First/last recorded frame's metadata per camera this session
        self._session_first_frame_meta: List[Optional[Dict]] = [None] * self.nb_cameras
        self._session_last_frame_meta: List[Optional[Dict]] = [None] * self.nb_cameras

        # Frames lost this session
        self._session_dropped: List[int] = [0] * self.nb_cameras    # received but writer queue was full
        self._session_missed: List[int] = [0] * self.nb_cameras     # triggered but never received
        self._queue_warned: List[bool] = [False] * self.nb_cameras

        # Trigger pulses when recording starts and stops (None means immediately)
        self._pulse_trackers: List[PulseTracker] = [PulseTracker() for _ in self.cameras]
        self._sync_lock = Lock()
        self._sync_offsets: Optional[List[int]] = None      # sync_index - pulse count, per camera
        self._sync_restarts: Optional[List[int]] = None     # The trackers' restarts when these were computed
        self._first_pulse: Optional[List[int]] = None
        self._recording_start = 0.0
        self._last_pulse: Optional[List[int]] = None
        self._prev_pulse: List[Optional[int]] = [None] * self.nb_cameras
        self._last_pulse_reached: List[Event] = [Event() for _ in self.cameras]

        self._finished_saving_events: List[Event] = [Event() for _ in self.cameras]
        for event in self._finished_saving_events:
            event.set()

        self._metadata = {'sessions': []}

    # Camera property pass-through

    def __getattr__(self, name: str) -> Any:
        """
        Pass-through getter for camera properties.
        Returns the value if all cameras agree, None otherwise.
        """
        # Avoid infinite recursion during initialization
        if name.startswith('_') or name not in BROADCAST_CAM_PROPS:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        # Check if we have cameras
        if not self.cameras:
            return None

        # Get values from all cameras
        values = []
        for cam in self.cameras:
            try:
                values.append(getattr(cam, name))
            except AttributeError:
                return None

        # Return value if all cameras agree, None otherwise
        if len(set(map(str, values))) == 1:  # Use str() for unhashable types like lists
            return values[0]
        return None

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Pass-through setter for camera properties.
        Broadcasts the value to all cameras.
        """
        # Handle private attributes and non-camera properties normally
        if name.startswith('_') or name not in BROADCAST_CAM_PROPS:
            super().__setattr__(name, value)
            return

        # Broadcast to all cameras
        if hasattr(self, 'cameras'):
            for cam in self.cameras:
                try:
                    setattr(cam, name, value)
                except Exception as e:
                    logger.error(f"Could not set '{name}' on camera {cam.name}: {e}")

    def get_camera_property_range(self, name: str) -> Optional[Tuple[Any, Any]]:
        """
        Get the range for a camera property across all cameras.
        Returns the most restrictive range (max of mins, min of maxes).
        """
        if not self.cameras:
            return None

        range_attr = f"{name}_range"
        mins, maxes = [], []

        for cam in self.cameras:
            try:
                r = getattr(cam, range_attr)
                if r:
                    mins.append(r[0])
                    maxes.append(r[1])
            except AttributeError:
                pass

        if mins and maxes:
            return (max(mins), min(maxes))
        return None

    # Framerate (special case)

    @property
    def framerate(self) -> Optional[float]:
        return self._framerate

    @framerate.setter
    def framerate(self, value: float):
        """Sets the framerate for the whole system (incl external trigger)."""
        new_framerate = float(value)
        self._framerate = new_framerate

        if self.hardware_triggered:
            # Hardware trigger controls timing: update trigger if already running
            if self._acquiring.is_set() and self._trigger_instance:
                self._trigger_instance.start(self._framerate)
                for tracker in self._pulse_trackers:
                    tracker.reset_timing()

        # Framerate set on each camera directly for *both* software and hardware, so they are all consistent
        # (even if it's not actually changing the cameras internal pacers in hardware trigger modes)
        for cam in self.cameras:
            try:
                cam.framerate = new_framerate
            except Exception as e:
                logger.error(f"Could not set framerate on camera {cam.name}: {e}")

        # Verify all cameras accepted the framerate
        # (rel_tol because cameras clamp/quantize, e.g. 59.9988 for requested 60 fps)
        if not all(math.isclose(cam.framerate, new_framerate, rel_tol=1e-3) for cam in self.cameras):
            logger.warning("Not all cameras could be set to the requested framerate.")
        else:
            logger.debug(f"All cameras successfully set to {new_framerate} fps.")

    @property
    def framerate_range(self) -> Optional[Tuple[float, float]]:
        """Get the most restrictive framerate range across all cameras."""
        return self.get_camera_property_range('framerate')

    @property
    def measured_framerate(self) -> Tuple[float, ...]:
        """Returns the actual measured framerate for all cameras."""
        return tuple(round(cam.measured_framerate, 2) for cam in self.cameras)

    # Trigger setup

    def _initialize_trigger(self):

        if not self.config.get('hardware_trigger', False):
            self._trigger_instance = None
            return

        trigger_conf = self.config.get('trigger', {})
        trigger_type = trigger_conf.get('type', '')

        if not trigger_type:
            logger.error("Config contains 'hardware_trigger: true', but no trigger 'type' found.")
            self._trigger_instance = None

        elif trigger_type == 'camera':
            primary_cam_name = trigger_conf.get('name')

            if not primary_cam_name:
                logger.error("Camera trigger requires 'name' in config. Disabling trigger.")
                self._trigger_instance = None
            else:
                primary_camera = next((cam for cam in self.cameras if cam.name == primary_cam_name), None)

                if not primary_camera:
                    logger.error(f"Camera '{primary_cam_name}' for trigger not found among connected cameras.")
                    self._trigger_instance = None
                else:
                    self._trigger_instance = CameraTrigger(primary_camera=primary_camera, config=trigger_conf)

        elif trigger_type == 'raspberry':
            self._trigger_instance = RaspberryTrigger(config=trigger_conf)

        elif trigger_type == 'arduino':
            self._trigger_instance = ArduinoTrigger(config=trigger_conf)

        elif trigger_type == 'ftdi':
            self._trigger_instance = FTDITrigger(config=trigger_conf)
            logger.info("FTDI Trigger is not recommended for high-precision applications.")

        else:
            logger.error(f"Trigger 'type' '{trigger_type}' is not valid.")
            self._trigger_instance = None

        # trigger created but failed to connect -> nulled
        if self._trigger_instance and not self._trigger_instance.connected:
            logger.error('Hardware trigger device failed to connect.')
            self._trigger_instance = None

        # if this point is reached but self._trigger_instance is None : cameras are stuck waiting for a pulse
        # -> force them to software trigger
        if self._trigger_instance is None:
            logger.warning('No valid hardware trigger found. Forcing all cameras to software trigger mode.')
            self.hardware_triggered = False

    # Camera connection

    def connect_cameras(self):
        """Discovers and connects to all available cameras using the camera factory."""

        logger.debug("Discovering cameras...")

        configured_sources = self.config.get('sources', {})
        if not configured_sources:
            logger.warning("No cameras defined in the 'sources' section of the config file.")
            return

        wants_webcams = any(str(c.get('vendor', '')).lower() == 'webcam' for c in configured_sources.values())

        # Get a list of all physically present devices from the factory
        all_discovered_devices = CameraFactory.discover_cameras(include_webcams=wants_webcams)

        if not all_discovered_devices:
            logger.warning("No cameras found.")
            return

        # Create a lookup from serial number to the device info object
        device_lookup = {dev['serial']: dev for dev in all_discovered_devices}

        claimed_serials = set()

        # Define the list of global keys that can be applied to cameras
        valid_global_settings = [
            'exposure', 'gain', 'gamma', 'pixel_format', 'black_level',
            'binning', 'framerate', 'hardware_trigger', 'roi'
        ]

        # Create a base dictionary of global settings found in the config
        base_cam_config = {
            key: self.config[key] for key in valid_global_settings if key in self.config
        }

        for friendly_name, cam_config in configured_sources.items():
            serial = str(cam_config.get('serial', ''))  # ensure serial is a string
            vendor = cam_config.get('vendor')  # for serial-less lookup

            device_info = None

            if serial:
                # Case 1: Serial is provided, find it directly
                device_info = device_lookup.get(serial)
                if not device_info:
                    logger.warning(f"Skipping '{friendly_name}': camera with serial {serial} not found.")
                    continue
            else:
                # Case 2: No serial provided, find an unclaimed camera of the specified vendor
                if not vendor:
                    logger.warning(f"Skipping '{friendly_name}': must provide a 'vendor' if 'serial' is omitted.")
                    continue

                # Find the first available camera of the right vendor that hasn't been claimed
                for dev in all_discovered_devices:
                    if dev['vendor'].lower() == vendor.lower() and dev['serial'] not in claimed_serials:
                        device_info = dev
                        serial = dev['serial']  # Get the serial for future reference
                        logger.info(f"Assigning unclaimed {vendor} camera (S/N: {serial}) to '{friendly_name}'.")
                        break  # stop after finding one

                if not device_info:
                    logger.warning(f"Skipping '{friendly_name}': No unclaimed '{vendor}' cameras available.")
                    continue

            # Once a device is chosen (either by serial or by vendor), get the camera instance
            cam = CameraFactory.get_camera(device_info)

            if cam:
                try:
                    claimed_serials.add(serial)

                    cam.name = friendly_name

                    # start with a copy of the global settings
                    final_settings = base_cam_config.copy()

                    # identify all camera-specific settings from the config
                    camera_specific_settings = {
                        k: v for k, v in cam_config.items()
                        if k in valid_global_settings
                    }
                    nested_settings = cam_config.get('settings', {})
                    if nested_settings:
                        logger.warning(
                            '[DEPRECATION] Nested "settings" block inside cameras configs will be deprecated.')
                        # Merge nested settings into the specific settings
                        camera_specific_settings.update(nested_settings)

                    # Store this dictionary of overrides for later use in metadata
                    self._camera_setting_overrides[friendly_name] = camera_specific_settings

                    # Apply the final, merged configuration to the camera
                    final_settings.update(camera_specific_settings)
                    cam.connect(config=final_settings)

                    # Add the successfully connected camera to our list
                    self.cameras.append(cam)

                    # Use the user-defined color from the config, or fall back to a default
                    color = cam_config.get('color', CAMERAS_COLOURS[len(self.cameras) % len(CAMERAS_COLOURS)])
                    self.camera_colours[cam.unique_id] = f"#{color}"

                    logger.info(f"Successfully connected to {cam}")

                except Exception as e:
                    logger.error(f"Failed to connect or configure camera '{friendly_name}' (S/N: {serial}): {e}")

    def disconnect_cameras(self):
        """Cleanly disconnect all cameras."""

        for cam in self.cameras:
            if cam.is_connected:
                cam.disconnect()

        logger.info("All cameras disconnected.")

    # Acquisition control

    def start_acquisition(self):
        """Starts all background threads for grabbing and displaying frames."""

        if self._acquiring.is_set():
            logger.info("Acquisition is already running.")
            return

        if self.nb_cameras == 0:
            logger.error("No cameras connected. Cannot start acquisition.")
            return

        self._acquiring.set()
        self._threads = []

        self._acquisition_start_ns = time.monotonic_ns()
        self._pulse_trackers = [PulseTracker() for _ in self.cameras]
        self._sync_offsets = None
        self._last_arrivals_ns = [self._acquisition_start_ns] * self.nb_cameras

        if self.hardware_triggered:
            self._trigger_instance.start(self._framerate)

        for i, cam in enumerate(self.cameras):
            # Start one grabber and one writer thread per camera
            g = Thread(target=self._grabber_thread, args=(i,), daemon=True)
            w = Thread(target=self._writer_thread, args=(i,), daemon=True)
            self._threads.extend([g, w])
            g.start()
            w.start()

        Thread(target=self._probe_encoders, daemon=True).start()

        logger.info(f"Acquisition started with {self.nb_cameras} cameras.")

    def stop_acquisition(self):
        """Stops all acquisition threads."""

        if not self._acquiring.is_set():
            return

        if self._recording.is_set():
            self.stop_recording()  # returns immediately, finalisation continues in background

        self._acquiring.clear()

        logger.debug("Stopping acquisition threads...")

        for thread in self._threads:
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.debug(f"Thread {thread.name} is still finishing in the background.")

        pending_corrections = sum(1 for t in self._correction_threads if t.is_alive())
        if pending_corrections:
            logger.info(f"Framerate correction still running in the background.")

        # stop trigger if enabled
        if self.hardware_triggered:
            self._trigger_instance.stop()

        # Clean up session folder if it's empty
        rm_if_empty(self.full_path)

        logger.info("Acquisition stopped.")

    # Recording control

    @staticmethod
    def _set_process_priority(high: bool):
        """Raises or restores process priority (Windows only; priority classes don't exist elsewhere)."""

        if platform.system() != 'Windows':
            return
        try:
            priority = psutil.HIGH_PRIORITY_CLASS if high else psutil.NORMAL_PRIORITY_CLASS
            psutil.Process().nice(priority)
        except psutil.Error as e:
            logger.debug(f"Could not change process priority: {e}")

    def start_recording(self):
        """Begins a recording session, signalling the writer threads to save frames."""

        if not self._record_lock.acquire(blocking=False):
            logger.warning("Cannot start recording: still finishing the previous session.")
            return

        try:
            if not self._acquiring.is_set():
                logger.error("Cannot record, acquisition is not running.")
                return

            if self._recording.is_set():
                logger.warning("Already recording.")
                return

            self._set_process_priority(high=True)

            self.full_path.mkdir(parents=True, exist_ok=True)

            # Prepare metadata snapshot for this session
            keys_order = ['exposure', 'gain', 'gamma', 'black_level', 'pixel_format',
                          'binning', 'binning_mode', 'roi', 'save_format']
            session_config = {k: self.config[k] for k in keys_order if k in self.config}

            if session_config.get('save_format') != 'mp4' and self.config.get('save_quality'):
                session_config['save_quality'] = self.config.get('save_quality')

            # Prepare metadata for this new session
            session_metadata = {
                'session_nb': len(self._metadata['sessions']),
                'start_time': datetime.now().timestamp(),
                'end_time': None,
                'duration': 0.0,
                'hardware_triggered': self.hardware_triggered
            }
            if self.hardware_triggered:
                session_metadata['trigger_frequency'] = self.framerate
            session_metadata.update(session_config)
            session_metadata['cameras'] = {}  # this will be populated at the end of a recording

            self._metadata['sessions'].append(session_metadata)

            # Reset the frame counters for the new session
            self._session_frame_counts = [0] * self.nb_cameras
            self._session_first_frame_meta = [None] * self.nb_cameras
            self._session_last_frame_meta = [None] * self.nb_cameras
            self._session_dropped = [0] * self.nb_cameras
            self._session_missed = [0] * self.nb_cameras
            self._queue_warned = [False] * self.nb_cameras

            # Leftovers from an aborted session: discard
            for q in self._writer_queues:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except Empty:
                        break

            for event in self._last_pulse_reached:
                event.clear()

            self._last_pulse = None
            self._recording_start = time.monotonic()

            if not self.hardware_triggered or not self._framerate or self._framerate <= 0:
                self._first_pulse = None
            else:
                self._first_pulse =  common_pulse(self._pulse_trackers, 1e9 / self._framerate, time.monotonic_ns())

            self._prev_pulse = [p - 1 for p in self._first_pulse] if self._first_pulse else [None] * self.nb_cameras

            if self.hardware_triggered and self._first_pulse is None:
                logger.warning(
                    "Could not align the cameras on a common trigger pulse: videos may start a few frames apart."
                )

            # signal that writers can start
            self._recording.set()

            logger.info(f"Recording started. Saving to: {self.full_path}")
        finally:
            self._record_lock.release()

    def stop_recording(self):
        """Pauses the current recording session"""

        self._record_lock.acquire()
        handed_off = False
        try:
            if not self._recording.is_set():
                return

            if self._first_pulse is not None:
                elapsed = int((time.monotonic() - self._recording_start) * self._framerate)
                nb_pulses = 3 + max(elapsed, *(t.count - p for t, p in zip(self._pulse_trackers, self._first_pulse)))
                self._last_pulse = [p + nb_pulses for p in self._first_pulse]

                deadline = time.monotonic() + max(2.0, 10 / self._framerate)
                for event in self._last_pulse_reached:
                    event.wait(timeout=max(0.0, deadline - time.monotonic()))

            end_ts = datetime.now().timestamp()

            self._recording.clear()

            logger.info("Finishing writing for current session...")

            # We calculate and store session duration *before* asking the threads to stop
            curr_session = self._metadata['sessions'][-1]

            start_ts = curr_session['start_time']
            duration = end_ts - start_ts if end_ts > start_ts else 0.0

            curr_session['end_time'] = end_ts
            curr_session['duration'] = duration

            finalize_thread = Thread(target=self._finalize_session, args=(curr_session, duration), daemon=True)
            finalize_thread.start()
            handed_off = True
        finally:
            if not handed_off:
                self._record_lock.release()

    def _finalize_session(self, curr_session: Dict[str, Any], duration: float):
        """
        Background worker for stop_recording(): waits for writers to close, builds
        session metadata block, saves metadata.json, kicks off framerate corrections.
        """
        try:
            # Wait for all writer threads to confirm they have finished
            for event in self._finished_saving_events:
                waited = 0.0
                while not event.wait(timeout=15.0):
                    waited += 15.0
                    if waited >= 300.0:
                        logger.warning("A writer did not confirm completion within 300s. Metadata may be incomplete.")
                        break
                    logger.info("Still waiting for a writer to finish closing its file...")

            cameras_data = {}
            corrections: List[Tuple[Path, float, float]] = []
            for i, cam in enumerate(self.cameras):
                frames = self._session_frame_counts[i]
                actual_fps = (frames / duration) if duration > 0 else 0.0

                save_format = (self.config.get('sources', {})
                               .get(cam.name, {})
                               .get('save_format', self.config.get('save_format', 'mp4')))

                if save_format == 'mp4' and frames > 0:
                    video_path = self.full_path / f"{self.session_name}_{cam.name}_session{curr_session['session_nb']}.mp4"

                    if curr_session['hardware_triggered']:
                        true_fps = cam.framerate
                    else:
                        true_fps = (frames + self._session_dropped[i]) / duration if duration > 0 else 0.0

                    corrections.append((video_path, cam.framerate, true_fps))

                # Build the final data block for this camera
                cam_data_block = {
                    'serial': cam.unique_id,
                    'model': cam.model,
                    'frames_recorded': frames,
                    'theoretical_framerate': cam.framerate,
                    'actual_framerate': round(actual_fps, 3),
                    'encoding': self._session_encoding_params[i]
                }

                # Cross-camera sync summary
                first_meta = self._session_first_frame_meta[i] or {}
                last_meta = self._session_last_frame_meta[i] or {}
                first_sync, last_sync = first_meta.get('sync_index'), last_meta.get('sync_index')

                sync_block = {
                    'first_frame_number': first_meta.get('frame_number'),
                    'last_frame_number': last_meta.get('frame_number'),
                    'first_timestamp': first_meta.get('timestamp'),
                    'last_timestamp': last_meta.get('timestamp'),
                    'first_sync_index': first_sync,
                    'last_sync_index': last_sync,
                }
                sync_block['first_trigger_index'] = first_meta.get('trigger_index')
                sync_block['last_trigger_index'] = last_meta.get('trigger_index')

                # Received but not saved (encoder or disk too slow?) or triggered but never received
                dropped = self._session_dropped[i]
                missed = self._session_missed[i] if self._first_pulse is not None else None # None = can't say which

                sync_block['dropped_frames'] = dropped
                sync_block['missed_frames'] = missed

                if dropped or missed:
                    logger.error(
                        f"Cam {cam.name}: INCOMPLETE recording, {dropped} frames dropped (writer too slow), "
                        f"{missed or 0} never received. See the trigger_index column in the *_frames.csv file."
                    )

                cam_data_block['sync'] = sync_block

                overrides = self._camera_setting_overrides.get(cam.name, {})
                if overrides:
                    cam_data_block['settings_overrides'] = overrides

                cameras_data[cam.name] = cam_data_block

            curr_session['cameras'] = cameras_data
            self.save_metadata()

            if corrections:
                self._correction_threads = [t for t in self._correction_threads if t.is_alive()]
                correction_thread = Thread(target=self._run_framerate_corrections, args=(corrections,))
                correction_thread.start()
                self._correction_threads.append(correction_thread)

            self._set_process_priority(high=False)

            logger.info("Recording paused. Files saved.")
        finally:
            self._record_lock.release()

    # Threading

    def _compute_sync_index(self, cam_idx: int, pulse: int) -> Optional[int]:
        """
        Computes a frame index that is comparable across cameras: from the trigger pulses, or only from the arrival
        time (can be off by one between cameras) without hardware trigger or until the cameras are aligned
        """
        if self._acquisition_start_ns is None or not self._framerate or self._framerate <= 0:
            return None

        now_ns = time.monotonic_ns()
        period_ns = 1e9 / self._framerate
        time_index = round((now_ns - self._acquisition_start_ns) / period_ns)

        if not self.hardware_triggered:
            return time_index

        with self._sync_lock:
            restarts = [t.restarts for t in self._pulse_trackers]

            if self._sync_offsets is None or restarts != self._sync_restarts:
                self._sync_offsets = None
                pulses = common_pulse(self._pulse_trackers, period_ns, now_ns)

                if pulses is not None:
                    index = time_index + pulses[cam_idx] - pulse
                    self._sync_offsets = [index - p for p in pulses]
                    self._sync_restarts = restarts

            return time_index if self._sync_offsets is None else pulse + self._sync_offsets[cam_idx]

    def _enqueue_write(self, cam_idx: int, pulse: int, frame: np.ndarray, frame_data: Dict[str, Any]):

        first = self._first_pulse[cam_idx] if self._first_pulse else None
        last = self._last_pulse[cam_idx] if self._last_pulse else None

        if first is not None:
            if pulse < first or self._last_pulse_reached[cam_idx].is_set():
                return

            frame_data['trigger_index'] = pulse - first

            current = pulse if last is None else min(pulse, last + 1)
            self._session_missed[cam_idx] += max(0, current - self._prev_pulse[cam_idx] - 1)
            self._prev_pulse[cam_idx] = pulse

        if last is None or pulse <= last:
            cam_name = self.cameras[cam_idx].name
            w_queue = self._writer_queues[cam_idx]

            try:
                w_queue.put_nowait((frame, frame_data))
                if not self._queue_warned[cam_idx] and w_queue.qsize() >= self.buffer_size / 2:
                    self._queue_warned[cam_idx] = True
                    logger.warning(
                        f"Cam {cam_name}: Writer queue is half full, the encoder or disk can't keep up. "
                        f"Frames will be dropped if this continues."
                    )

            except queue.Full:
                self._session_dropped[cam_idx] += 1

                if self._session_dropped[cam_idx] % 100 == 1:
                    logger.error(f"Cam {cam_name}: Writer queue is full. "
                                 f"{self._session_dropped[cam_idx]} recording frame(s) dropped so far.")

        if last is not None and pulse >= last:
            self._last_pulse_reached[cam_idx].set()

    def _grabber_thread(self, cam_idx: int):
        """Dedicated thread to continuously grab frames from a single camera."""

        cam = self.cameras[cam_idx]
        tracker = self._pulse_trackers[cam_idx]
        lock = self._latest_frame_locks[cam_idx]

        while self._acquiring.is_set():
            try:
                if not cam.is_grabbing:
                    cam.start_grabbing()

                frame, frame_data = cam.grab_frame(timeout_ms=2000)

                if frame is not None:

                    arrival_ns = time.monotonic_ns()
                    self._last_arrivals_ns[cam_idx] = arrival_ns

                    pulse = tracker.update(frame_data.get('frame_number'), frame_data.get('timestamp'), arrival_ns)
                    frame_data['sync_index'] = self._compute_sync_index(cam_idx, pulse)

                    # Update the shared buffer for any other thread to read
                    with lock:
                        self._latest_frames[cam_idx] = (frame, frame_data)

                    if self._recording.is_set():
                        self._enqueue_write(cam_idx, pulse, frame, frame_data)

            except Exception as e:
                if self._acquiring.is_set():
                    logger.error(f"Cam {cam.name}: {e}")

                    # Timeouts are expected/frequent (e.g. missed trigger pulse)
                    if not isinstance(e, TimeoutError):
                        time.sleep(1)

        cam.stop_grabbing()

    def _writer_thread(self, cam_idx: int):
        """
        Dedicated thread to write frames from a queue to a file.
        This thread manages the lifecycle of a FrameWriter object.
        """
        cam = self.cameras[cam_idx]
        w_queue = self._writer_queues[cam_idx]
        self._writers[cam_idx] = None

        while self._acquiring.is_set():
            # State A - Waiting to start a new recording session
            if self._recording.is_set() and self._writers[cam_idx] is None:
                self._finished_saving_events[cam_idx].clear()

                try:
                    first_frame, first_frame_data = w_queue.get(timeout=2.0)

                    curr_session_idx = len(self._metadata['sessions']) - 1

                    self._writers[cam_idx] = self._create_writer(cam, curr_session_idx)
                    writer = self._writers[cam_idx]

                    logger.debug(f"Writer for {cam.name} created: {type(writer).__name__}")

                    writer.write(first_frame, first_frame_data)
                    self._record_frame_meta(cam_idx, first_frame_data)

                except Empty:
                    # If we timeout waiting for the first frame, it means the
                    # grabber isn't feeding the writer queue - so we should log it and try again
                    logger.warning(f"Cam {cam.name}: Timed out waiting for first frame to record. Trying again.")
                    continue  # skip to the next loop iteration to try again

                except Exception as e:
                    self._abort_recording(cam_idx, e)
                    continue

            # State B - Actively writing frames
            writer = self._writers[cam_idx]
            if self._recording.is_set() and writer:
                try:
                    frame, frame_data = w_queue.get(timeout=1.0)
                    writer.write(frame, frame_data)
                    self._record_frame_meta(cam_idx, frame_data)
                except Empty:
                    # this is less critical, just means a momentary lull in frames
                    continue
                except Exception as e:
                    # A failed write is usually fatal (disk full, dead FFmpeg pipe),
                    # so the whole session should abort (but still finalising metadata like a normal stop)
                    self._abort_recording(cam_idx, e)
                    continue

            # State C - Recording has been paused/stopped
            if not self._recording.is_set() and not self._finished_saving_events[cam_idx].is_set():
                # The recording flag was turned off, so we need to finalize
                # First drain any remaining frames from the queue
                if writer:
                    while not w_queue.empty():
                        try:
                            frame, frame_data = w_queue.get_nowait()
                            writer.write(frame, frame_data)
                            self._record_frame_meta(cam_idx, frame_data)
                        except Empty:
                            break
                        except Exception as e:
                            logger.error(f"Writer for {cam.name} failed while draining queue: {e}")
                            break

                self._finalize_writer(cam_idx)

            # State D - Idle, not recording
            if not self._recording.is_set() and self._writers[cam_idx] is None:
                # sleep to prevent this thread from busy-waiting
                time.sleep(0.1)

        # Safety: if acquisition stops with a writer still open, finalise it
        self._finalize_writer(cam_idx)

    def _abort_recording(self, cam_idx: int, error: Exception):
        """
        Called from a writer thread when writing fails irrecoverably (disk full, dead FFmpeg pipe etc). Finalises the write.
        """
        logger.error(f"Writer for {self.cameras[cam_idx].name} failed: {error}. Aborting recording session.")
        self._finalize_writer(cam_idx)
        self.stop_recording()

    def _record_frame_meta(self, cam_idx: int, frame_data: Dict[str, Any]):
        """
        Tracks first and last frame metadata written this session (per-camera frame_number/timestamp/sync_index)
        """
        if self._session_first_frame_meta[cam_idx] is None:
            self._session_first_frame_meta[cam_idx] = frame_data
        self._session_last_frame_meta[cam_idx] = frame_data

    def _finalize_writer(self, cam_idx: int):
        """Closes a camera's writer (if open), records its stats, and signals completion."""

        writer = self._writers[cam_idx]
        if writer is not None:
            self._session_frame_counts[cam_idx] = writer.frame_count
            self._session_encoding_params[cam_idx] = writer.encoding_params

            try:
                writer.close()
            except Exception as e:
                logger.error(f"Error closing writer for {self.cameras[cam_idx].name}: {e}")

            self._writers[cam_idx] = None  # set writer to None to signal it's closed

        self._finished_saving_events[cam_idx].set()

    def _probe_encoders(self):
        """Find a working video encoder, in a bg thread."""
        for cam in self.cameras:
            save_format = self.config.get('sources', {}).get(cam.name, {}).get('save_format', self.config.get('save_format', 'mp4'))

            if save_format == 'mp4':
                try:
                    self._create_writer(cam, 0, probe_only=True)
                except Exception as e:
                    logger.error(f"No working video encoder for {cam.name}: {e}")

    def _create_writer(self, cam: AbstractCamera, session_idx: int, probe_only: bool = False) -> FrameWriter:
        """Factory method to instantiate the correct writer based on config."""

        # Get the camera-specific config, if it exists
        cam_config = self.config.get('sources', {}).get(cam.name, {})

        # Check for a per-camera override, otherwise use the global setting
        save_format = cam_config.get('save_format', self.config.get('save_format', 'mp4'))
        save_quality = cam_config.get('save_quality', self.config.get('save_quality', 90))

        # Get per-camera profile override (None if not specified)
        profile_override = cam_config.get('profile')

        base_path = self.full_path / f"{self.session_name}_{cam.name}_session{session_idx}"

        # Common parameters for all writers
        writer_params = {
            'pixel_format': cam.pixel_format,
            'width': cam.roi[2],
            'height': cam.roi[3],
            'framerate': cam.framerate,
            'cam_name': cam.name,
        }

        if save_format == 'mp4':
            # For video
            ffmpeg_config = self.config.get('ffmpeg', {})

            profile = ffmpeg_config.get('profile')

            return FFmpegWriter(
                filepath=base_path.with_suffix('.mp4'),
                ffmpeg_path=ffmpeg_config.get('path', 'ffmpeg'),
                params=ffmpeg_config.get('params', {}),
                use_gpu=ffmpeg_config.get('gpu', False),
                profile=profile_override if profile_override else profile,
                probe_only=probe_only,
                **writer_params
            )
        else:
            # For image sequences
            return ImageSequenceWriter(
                folder=base_path,
                ext=save_format,
                quality=save_quality,
                **writer_params
            )

    def _run_framerate_corrections(self, corrections: List[Tuple[Path, float, float]]):
        """Background worker that remuxes a batch of recorded files to their true measured framerate."""

        for video_path, nominal_fps, actual_fps in corrections:
            self._correct_video_framerate(video_path, nominal_fps, actual_fps)

    def _correct_video_framerate(self, filepath: Path, nominal_fps: float, actual_fps: float):
        """
        Remuxes a video file to the true measured framerate
        """

        if not filepath.exists() or actual_fps <= 0 or nominal_fps <= 0:
            return

        ffmpeg_path = shutil.which(self.config.get('ffmpeg', {}).get('path', 'ffmpeg'))
        if not ffmpeg_path or not os.access(ffmpeg_path, os.X_OK):
            logger.warning(f"Could not find FFmpeg to remux {filepath.name}; leaving file as-is.")
            return

        logger.info(f"Remuxing {filepath.name} at {actual_fps:.3f} fps.")

        temp_filepath = filepath.with_suffix('.temp.mp4')

        scale = nominal_fps / actual_fps

        command = [
            ffmpeg_path, '-y',
            '-itsscale', f'{scale:.6f}',
            '-i', str(filepath.resolve()),
            '-c', 'copy',
            str(temp_filepath)
        ]

        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            if not safe_replace(str(temp_filepath), str(filepath)):
                logger.error(f"Could not rename {temp_filepath}.")

        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error(f"FFmpeg failed to remux {filepath.name}: {e}")

            if isinstance(e, subprocess.CalledProcessError):
                logger.error(f"FFmpeg stderr:\n{e.stderr}")

            if temp_filepath.exists():
                os.remove(temp_filepath)

    def take_snapshot(self) -> bool:
        """Takes a snapshot from all cameras (tries to sync)."""

        if not self.acquiring:
            logger.warning("Cannot take snapshot, acquisition is not running.")
            return False

        self.full_path.mkdir(parents=True, exist_ok=True)

        # Atomically copy the latest frames from the shared state
        current_frames = []
        for i in range(self.nb_cameras):
            with self._latest_frame_locks[i]:
                frame_data = self._latest_frames[i]

            if frame_data is None:
                logger.error(f"Snapshot failed: No frame has been received from camera {self.cameras[i].name} yet.")
                return False

            current_frames.append(frame_data)

        # Reconcile frames
        frames, frames_datas = zip(*current_frames)

        # We only have one frame per camera, so we check if their IDs match
        first_frame_id = frames_datas[0].get('sync_index')
        is_synchronized = False
        if first_frame_id is not None:
            if all(dat.get('sync_index') == first_frame_id for dat in frames_datas[1:]):
                is_synchronized = True

        # Save
        if is_synchronized:
            logger.info(f"Saving synchronized frame set with ID: {first_frame_id}")
        else:
            logger.warning("Frame set is not synchronized. Saving latest available frames.")

        success = True

        now = datetime.now().strftime('%y%m%d-%H%M%S')
        for i, cam in enumerate(self.cameras):
            try:
                img_to_save = prepare_frame(frames[i], cam.pixel_format)
                snapshot_path = self.full_path / f"snapshot_{now}_{cam.name}.png"

                if not cv2.imwrite(str(snapshot_path.resolve()), img_to_save):
                    raise IOError("cv2.imwrite() failed, check file path and permissions.")

            except Exception as e:
                logger.error(f"Could not save snapshot for camera {cam.name}: {e}")
                success = False

        if success:
            logger.info(f"Snapshot saved in {self.full_path}")

        return success

    # Session and metadata

    @property
    def session_name(self) -> str:
        return self._session_name

    @session_name.setter
    def session_name(self, name: Optional[str]):
        if self._acquiring.is_set():
            raise RuntimeError("Cannot change session name while acquisition is running.")

        if not name:
            name = datetime.now().strftime('%y%m%d-%H%M%S')

        new_folder = exists_check(self._base_folder / name)
        self._session_name = new_folder.name

    @property
    def full_path(self) -> Path:
        return self._base_folder / self.session_name

    def save_metadata(self):
        """Saves the current session metadata to a JSON file."""
        self.full_path.mkdir(parents=True, exist_ok=True)
        meta_path = self.full_path / 'metadata.json'
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=4)

    # Properties

    @property
    def nb_cameras(self) -> int:
        return len(self.cameras)

    @property
    def acquiring(self) -> bool:
        """Returns True if acquisition is running."""
        return self._acquiring.is_set()

    @property
    def recording(self) -> bool:
        """Returns True if recording is active."""
        return self._recording.is_set()

    @property
    def busy_finalizing(self) -> bool:
        """
        True while a stopped session is still being finalised in the background (writers
        closing / metadata being written / remux running). Callers that are about to exit
        the process wait for this to clear, or the daemon threads doing that work
        get killed mid-write.
        """
        if self._record_lock.acquire(blocking=False):
            self._record_lock.release()
            lock_busy = False
        else:
            lock_busy = True

        return lock_busy or any(t.is_alive() for t in self._correction_threads)

    @property
    def hardware_triggered(self) -> bool:
        return self._trigger_instance is not None and self._trigger_instance.connected

    @property
    def nb_saved_frames(self) -> Tuple[int, ...]:
        """Count of frames saved in the current session, per camera."""
        return tuple(self._session_frame_counts)

    @property
    def nb_lost_frames(self) -> Tuple[int, ...]:
        """Count of frames lost in the current (or last) session, per camera."""
        return tuple(d + m for d, m in zip(self._session_dropped, self._session_missed))

    @property
    def silent_cameras(self) -> Tuple[bool, ...]:

        if not self.acquiring:
            return (False,) * self.nb_cameras

        timeout_ns = max(2.0, 3 / self._framerate if self._framerate else 0) * 1e9
        now = time.monotonic_ns()

        return tuple(now - t > timeout_ns for t in self._last_arrivals_ns)

    @property
    def nb_buffered_frames(self) -> Tuple[int, ...]:
        """Rough count of how many frames are currently in the buffers."""
        return tuple(q.qsize() for q in self._writer_queues)

    @property
    def colours(self) -> Dict[str, str]:
        """Alias for camera_colours."""
        return self.camera_colours

    # Context manager

    def __enter__(self):
        """Context manager entry: starts acquisition."""
        self.start_acquisition()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit: ensures threads and cameras are cleaned up."""
        self.stop_acquisition()
        self.disconnect_cameras()