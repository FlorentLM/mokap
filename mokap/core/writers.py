import csv
import logging
import os
import shutil
import subprocess
import shlex
import platform
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEBUG = False


def prepare_frame(frame: np.ndarray, pixel_format: str, supports_16bit: bool = True) -> np.ndarray:
    """
    Converts a camera frame (Bayer/RGB/RGBA/high-bitdepth Mono) into a BGR (or mono) array for cv2.imwrite
    """

    # High bit-depth monochrome
    if pixel_format in ('Mono10', 'Mono12', 'Mono16'):
        if supports_16bit:
            # Preserve bit depth for PNG/TIFF
            # Scale up to 16bit range
            if pixel_format == 'Mono10':
                return frame.astype(np.uint16) << 6

            if pixel_format == 'Mono12':
                return frame.astype(np.uint16) << 4

            return frame  # Mono16 is already uint16
        else:
            # Convert to 8 bit for JPG/BMP etc
            # (this is lossy)
            shift = {'Mono10': 2, 'Mono12': 4, 'Mono16': 8}[pixel_format]
            return (frame >> shift).astype(np.uint8)

    # Bayer pattern to BGR
    bayer_map = {
        'BayerRG8': cv2.COLOR_BAYER_RG2BGR, 'BayerGR8': cv2.COLOR_BAYER_GR2BGR,
        'BayerGB8': cv2.COLOR_BAYER_GB2BGR, 'BayerBG8': cv2.COLOR_BAYER_BG2BGR,
    }
    if pixel_format in bayer_map:
        return cv2.cvtColor(frame, bayer_map[pixel_format])

    # Standard colour conversions
    if pixel_format == 'RGB8':
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if pixel_format == 'RGBA8':
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

    # 8 bit mono or already BGR, return as is
    return frame


class FrameWriter(ABC):
    """
    Abstract base class for writing frames to disk.
    It defines the common interface for all writer types (e.g. video, image sequence).
    """

    INDEX_FIELDS = ('trigger_index', 'frame_number', 'timestamp', 'sync_index')

    def __init__(self,
            filepath: Union[Path, str],
            pixel_format: str,
            width: int,
            height: int,
            framerate: float,
            cam_name: str
        ):

        self.filepath = Path(filepath)
        self.pixel_format = pixel_format
        self.width = width
        self.height = height
        self.framerate = framerate
        self.cam_name = cam_name
        self.frame_count = 0

        # Each writer subclass must define its specific encoding parameters (for metadata logging)
        self._encoding_params: Dict[str, Any] = {}

        stem = self.filepath.stem if self.filepath.suffix == '.mp4' else self.filepath.name

        self.index_path = self.filepath.with_name(f'{stem}_frames.csv')

        self._index_file = None
        self._index_writer = None

    @property
    def encoding_params(self) -> Dict[str, Any]:
        """Returns the specific encoding parameters used by this writer instance."""
        return self._encoding_params

    def write(self, frame: np.ndarray, frame_data: Dict[str, Any]):
        """
        Writes a single frame
        Calls the internal format-specific writing method
        Increments the internal counter
        """
        self._write_frame(frame, frame_data)
        self._write_index(frame_data)
        self.frame_count += 1  # this counter is only incremented if _write_frame succeeds

    def _write_index(self, frame_data: Dict[str, Any]):
        if self._index_file is None:
            # line buffered so the index survives a crash
            self._index_file = open(self.index_path, 'w', newline='', encoding='utf-8', buffering=1)
            self._index_writer = csv.writer(self._index_file)
            self._index_writer.writerow(('saved_frame', *self.INDEX_FIELDS))

        self._index_writer.writerow((self.frame_count, *(frame_data.get(k) for k in self.INDEX_FIELDS)))

    @abstractmethod
    def _write_frame(self, frame: np.ndarray, frame_data: Dict[str, Any]):
        """The specific implementation for writing a frame."""
        raise NotImplementedError

    @abstractmethod
    def close(self):
        """Finalizes the writing process and closes any open resources."""
        if self._index_file is not None:
            self._index_file.close()

    def __repr__(self):
        return f"{self.__class__.__name__}(path='{self.filepath}', frames={self.frame_count})"


class ImageSequenceWriter(FrameWriter):
    """
    Writes frames as a sequence of individual image files (PNG, BMP, JPG, etc.)
    The filepath provided in the constructor is treated as the base name
    and is used as the folder to store the images
    """

    def __init__(self, folder: Union[Path, str], ext: str, quality: int, **kwargs):
        super().__init__(folder, **kwargs)

        self.ext = ext.lstrip('.').lower()
        self.quality = int(quality)
        self._imwrite_params = []

        # storing for metadata logging
        self._encoding_params = {
            'format': 'images',
            'extension': self.ext,
        }

        self._supports_16bit = self.ext in ('png', 'tif', 'tiff')

        if self.ext in ('jpg', 'jpeg'):
            # For JPEG: quality is a direct 0-100 scale

            self._encoding_params['quality'] = int(self.quality)
            self._imwrite_params = [cv2.IMWRITE_JPEG_QUALITY, int(self.quality)]

        elif self.ext == 'png':
            # For PNG: parameter is 'compression' (0-9)
            #   High quality (100) -> Low compression (1) -> Faster write, larger file
            #   Low quality (0) -> High compression (9) -> Slower write, smaller file

            compr_level = int(np.round(np.interp(self.quality, [0, 100], [9, 1])))

            self._encoding_params['compression'] = compr_level
            self._imwrite_params = [cv2.IMWRITE_PNG_COMPRESSION, compr_level]

            logger.info(f"ImageSequenceWriter: PNG quality {self.quality} mapped to compression level {compr_level}.")

        elif self.ext in ('tif', 'tiff'):
            # For TIFF:
            #   High quality (>= 95): No compression. Fast, huge files, raw data.
            #   Lower quality (< 95): Use lossy JPEG compression inside the TIFF container.

            if self.quality >= 95:
                # value 1 for no compression (ZLIB would be 8)

                self._imwrite_params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
                self._encoding_params['lossless'] = True

                logger.info(
                    f"ImageSequenceWriter: TIFF quality {self.quality} >= 95. Using no compression."
                )

            else:
                # JPEG compression (value 7) and pass the quality setting
                self._imwrite_params = [cv2.IMWRITE_TIFF_COMPRESSION, 7, cv2.IMWRITE_JPEG_QUALITY, int(self.quality)]

                self._encoding_params['lossless'] = False
                self._encoding_params['quality'] = int(self.quality)

                logger.info(
                    f"ImageSequenceWriter: TIFF quality {self.quality} < 95. Using JPEG compression inside TIFF."
                )

        elif self.ext == 'bmp':
            self._encoding_params['lossless'] = True

            logger.info(f"ImageSequenceWriter: BMP. Lossless encoding.")

        self.filepath.mkdir(parents=True, exist_ok=True)

    def _write_frame(self, frame: np.ndarray, frame_data: Dict[str, Any]):

        image_path = self.filepath / f"{str(self.frame_count).zfill(9)}.{self.ext}"

        try:
            img_to_write = prepare_frame(frame, self.pixel_format, self._supports_16bit)

            success = cv2.imwrite(str(image_path.resolve()), img_to_write, self._imwrite_params)
            if not success:
                raise IOError("cv2.imwrite() failed, check file path and permissions.")

        except Exception as e:
            logger.error(f"Failed to save frame {self.frame_count} to {image_path}: {e}")

            # re-raising to prevent frame_count from being incremented in the parent write() method
            raise IOError(f"Disk write failed for frame {self.frame_count}") from e

    def close(self):
        # For image sequences, nothing else to do
        super().close()


class FFmpegWriter(FrameWriter):
    """Writes frames to a video file by piping them to an FFmpeg subprocess."""

    # Recordings are randomly corrupted from this version (seen with FFmpeg 9.1 and NVIDIA driver 582)
    _VULKAN_BROKEN_SINCE = (9, 0, 0)

    _available_encoders = None
    _ffmpeg_version = None
    _encoders_lock = threading.Lock()
    _probe_results: Dict[tuple, Optional[str]] = {}  # test command -> error (None if it works)
    _probe_lock = threading.Lock()
    _warned: set = set()  # warnings already logged

    def __init__(self,
            filepath: Union[Path, str],
            ffmpeg_path: Union[Path, str],
            params: Dict,
            use_gpu: bool,
            profile: Optional[str] = None,
            probe_only: bool = False,
            **kwargs
        ):
        super().__init__(filepath, **kwargs)

        self.proc: Optional[subprocess.Popen] = None
        self._stderr_thread: Optional[threading.Thread] = None

        which_ffmpeg = shutil.which(str(ffmpeg_path))
        if not which_ffmpeg:
            raise OSError(f"Can't find FFmpeg. Is it installed?")

        ffmpeg_path = Path(which_ffmpeg)
        if not os.access(ffmpeg_path, os.X_OK):
            raise PermissionError(f"Can't run FFmpeg from `{ffmpeg_path}`. Is it executable?")

        self.ffmpeg_path = ffmpeg_path

        self._stderr_tail: deque = deque(maxlen=30)

        input_format_map = {
            'Mono8': 'gray',
            'BayerRG8': 'bayer_rggb8',
            'BayerGR8': 'bayer_grbg8',
            'BayerGB8': 'bayer_gbrg8',
            'BayerBG8': 'bayer_bggr8',
            'RGB8': 'rgb24',
            'BGR8': 'bgr24',
            'Mono10': 'gray10le',
            'Mono12': 'gray12le',
            'Mono16': 'gray16le',
        }
        input_pixel_fmt = input_format_map.get(self.pixel_format)

        if not input_pixel_fmt:
            raise ValueError(f"Unsupported pixel_format '{self.pixel_format}' for FFmpegWriter.")

        high_bitdepth = self.pixel_format in ('Mono10', 'Mono12', 'Mono16')

        # An encoder being listed by ffmpeg doesn't mean it actually works on this machine
        # (missing GPU, outdated driver, etc) so we try candidates in priority order
        candidates = self._get_priority_candidates(params, use_gpu, profile)

        success = False
        last_error = 'No candidate encoder profiles available'

        for param_key in candidates:

            # With several GPU, order can change
            errors = []
            for gpu in range(4 if 'vulkan' in param_key else 1):

                command = self._build_ffmpeg_command(
                    filepath=filepath,
                    param_key=param_key,
                    encoder_params_str=params[param_key],
                    input_pixel_fmt=input_pixel_fmt,
                    high_bitdepth=high_bitdepth,
                    vulkan_gpu=gpu,
                )

                error = self._probe_command(command)
                if error is None:
                    break
                errors.append(error)

            else:
                error = errors[0]

            if error is not None:
                last_error = error
                self._warn_once(f"FFmpeg profile '{param_key}' does not work on this machine: "
                                f"{re.sub(r' @ [0-9a-fx]+', '', error.splitlines()[0])}")
                continue

            if 'vulkan' in param_key and self._get_ffmpeg_version(self.ffmpeg_path) >= self._VULKAN_BROKEN_SINCE:
                self._warn_once(
                    f"FFmpeg 9+ can produce corrupted videos with '{param_key}'. "
                    f"Use FFmpeg 8 or another profile, or double-check your videos."
                )

            if probe_only:
                return

            logger.debug(f"Attempting FFmpeg profile '{param_key}' for '{self.cam_name}': {' '.join(command)}")

            try:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    bufsize=10 ** 8
                )
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Could not spawn FFmpeg with profile '{param_key}': {e}")
                continue

            # Just to give FFmpeg a moment to initialise
            time.sleep(0.25)

            if proc.poll() is None:
                # Still running, looks good
                self.proc = proc

                # Drain stderr from now on: unread pipe fills up and deadlocks FFmpeg,
                # which stops gets killed at close() -> corrupted file
                self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True)
                self._stderr_thread.start()

                self._encoding_params = {
                    'format': 'ffmpeg_video',
                    'encoder_profile': param_key,
                    'command': ' '.join(command)
                }
                logger.info(f"FFmpeg initialized for '{self.cam_name}' using profile '{param_key}'")
                success = True
                break

            else:
                # crashed: remember why and try next candidate
                try:
                    _, err_data = proc.communicate(timeout=2)
                    last_error = err_data.decode('utf-8', errors='replace').strip() or 'Unknown error'
                except Exception:
                    last_error = 'Unknown error'

                logger.warning(
                    f"FFmpeg profile '{param_key}' failed for '{self.cam_name}': {last_error.splitlines()[-1]}"
                )

                continue

        if not success:
            raise RuntimeError(
                f"FFmpegWriter failed to start any viable encoder for '{self.cam_name}'. Last error: {last_error}"
            )

    def _get_priority_candidates(self, params: Dict, use_gpu: bool, profile: Optional[str]) -> List[str]:
        """
        Returns the list of profile keys to try, from most to least preferred:
        explicitly requested profile first, then version- and availability-gated
        hardware profiles (if use_gpu), then the CPU profiles.
        """

        candidates: List[str] = []

        if profile:
            if profile in params:
                candidates.append(profile)
            else:
                logger.warning(
                    f"Requested FFmpeg profile '{profile}' not found in config's 'params' section. Falling back to auto-selection."
                )

        if use_gpu:
            ffmpeg_version = self._get_ffmpeg_version(self.ffmpeg_path)
            available_encoders = self._get_available_encoders(self.ffmpeg_path)
            system = platform.system()

            # (profile_key, encoder_name, minimum_ffmpeg_version as tuple)
            PRIORITY_MAP = {
                'Linux': [
                    ('gpu_nvenc_h264', 'h264_nvenc', (4, 0, 0)),
                    ('gpu_nvenc_h265', 'hevc_nvenc', (4, 0, 0)),
                    ('gpu_arc_av1', 'av1_qsv', (5, 0, 0)),
                    ('gpu_vaapi_intel', 'hevc_vaapi', (4, 0, 0)),
                    ('gpu_vaapi', 'hevc_vaapi', (4, 0, 0)),
                    ('gpu_arc_hevc', 'hevc_qsv', (5, 0, 0)),
                    ('gpu_vulkan_h264', 'h264_vulkan', (8, 0, 0)),
                    ('gpu_vulkan_h265', 'hevc_vulkan', (8, 0, 0)),
                ],
                'Windows': [
                    ('gpu_nvenc_h264', 'h264_nvenc', (4, 0, 0)),
                    ('gpu_nvenc_h265', 'hevc_nvenc', (4, 0, 0)),
                    ('gpu_arc_av1', 'av1_qsv', (5, 0, 0)),
                    ('gpu_amf_h264', 'h264_amf', (4, 0, 0)),
                    ('gpu_amf_h265', 'hevc_amf', (4, 0, 0)),
                    ('gpu_arc_hevc', 'hevc_qsv', (5, 0, 0)),
                    ('gpu_vulkan_h264', 'h264_vulkan', (8, 0, 0)),
                    ('gpu_vulkan_h265', 'hevc_vulkan', (8, 0, 0)),
                ],
                'Darwin': [
                    ('gpu_videotoolbox', 'hevc_videotoolbox', (4, 0, 0)),
                ]
            }

            for profile_key, encoder_name, min_version in PRIORITY_MAP.get(system, []):

                if ffmpeg_version < min_version:
                    continue
                if 'vulkan' in profile_key and ffmpeg_version >= self._VULKAN_BROKEN_SINCE:
                    continue
                if profile_key == 'gpu_vaapi_intel' and not self._uses_intel_gpu(params.get(profile_key, '')):
                    continue
                if profile_key in params and encoder_name in available_encoders and profile_key not in candidates:
                    candidates.append(profile_key)

        # Always add CPU fallbacks at the end ('cpu_x*' are legacy config key names)
        for cpu_key in ('cpu_h264', 'cpu_h265', 'cpu_x264', 'cpu_x265'):
            if cpu_key in params and cpu_key not in candidates:
                candidates.append(cpu_key)

        return candidates

    def _build_ffmpeg_command(self,
            filepath: Path,
            param_key: str,
            encoder_params_str: str,
            input_pixel_fmt: str,
            high_bitdepth: bool,
            vulkan_gpu: int = 0
        ) -> List[str]:
        """Build the complete FFmpeg command based on encoder type."""

        extra_input_args: List[str] = []
        extra_encoder_args: List[str] = []

        is_cpu = param_key.startswith('cpu')

        if 'vulkan' in param_key:
            # Vulkan requires hardware device initialisation
            extra_input_args = ['-init_hw_device', f'vulkan=vk:{vulkan_gpu}', '-filter_hw_device', 'vk']

            # Camera formats (grayscale, Bayer, RGB) need to be converted to one that Vulkan can handle
            vulkan_format = 'p010' if high_bitdepth else 'nv12'
            extra_encoder_args = ['-vf', f'format={vulkan_format},hwupload']

        elif 'vaapi' in param_key:
            # VAAPI needs a filter chain with hwupload
            vaapi_format = 'p010' if high_bitdepth else 'nv12'
            extra_encoder_args = ['-vf', f'format={vaapi_format},hwupload']

        elif 'videotoolbox' in param_key:
            # Inject the correct profile if not already specified
            if '-profile' not in encoder_params_str:
                extra_encoder_args = ['-profile', 'main10' if high_bitdepth else 'main']

        elif '-pix_fmt' not in encoder_params_str:  # Covers cpu, nvenc, qsv, amf
            # These encoders use the standard -pix_fmt flag at the end
            if high_bitdepth:
                output_pixel_fmt = 'yuv420p10le' if is_cpu else 'p010le'
            else:
                output_pixel_fmt = 'yuv420p' if is_cpu else 'nv12'
            extra_encoder_args = ['-pix_fmt', output_pixel_fmt]

            if is_cpu and input_pixel_fmt.startswith('bayer'):
                # ffmpeg's direct Bayer to yuv420p gives wrong colours
                extra_encoder_args = ['-vf', 'format=rgb24'] + extra_encoder_args

        command = [str(self.ffmpeg_path), '-hide_banner', '-nostats']
        command += extra_input_args
        command += [
            '-y',
            '-s', f'{self.width}x{self.height}',
            '-f', 'rawvideo',
            '-framerate', f'{self.framerate:.3f}',
            '-pix_fmt', input_pixel_fmt,
            '-i', 'pipe:0'
        ]
        command += shlex.split(encoder_params_str)
        command += extra_encoder_args
        # Fragmented mp4 so that the file stays playable even if FFmpeg is killed before finalising
        command += ['-movflags', '+frag_keyframe+empty_moov']
        command.append(str(filepath))

        return command

    def _probe_command(self, command: List[str]) -> Optional[str]:
        """
        Encodes a few blank frames (without writing a file) and returns any error.
        """
        test_command = command[:command.index('-movflags')] + ['-f', 'null', '-']
        test_command[test_command.index('-framerate') + 1] = '30'  # irrelevant here
        test_command[1:1] = ['-v', 'error']

        key = tuple(test_command)

        bytes_per_pixel = {'RGB8': 3, 'BGR8': 3, 'Mono10': 2, 'Mono12': 2, 'Mono16': 2}.get(self.pixel_format, 1)

        with FFmpegWriter._probe_lock:
            if key not in FFmpegWriter._probe_results:
                try:
                    result = subprocess.run(
                        test_command,
                        input=bytes(self.width * self.height * bytes_per_pixel * 5),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=15
                    )
                    error = None

                    if result.returncode != 0:
                        error = result.stderr.decode('utf-8', errors='replace').strip() or f'exit code {result.returncode}'

                except subprocess.TimeoutExpired:
                    error = 'test encode timed out'
                except OSError as e:
                    error = str(e)

                FFmpegWriter._probe_results[key] = error

            return FFmpegWriter._probe_results[key]

    @classmethod
    def _warn_once(cls, message: str):
        with cls._probe_lock:
            if message in cls._warned:
                return
            cls._warned.add(message)
        logger.warning(message)

    def _drain_stderr(self, proc: subprocess.Popen):
        """
        Drain stderr to prevent buffer deadlock, keeps a tail of output for diagnostics.
        """
        try:
            for line in proc.stderr:
                decoded = line.decode('utf-8', errors='replace').strip()
                if decoded:
                    self._stderr_tail.append(decoded)
                    if DEBUG:
                        logger.debug(f"FFmpeg [{self.cam_name}]: {decoded}")
        except Exception:
            pass

    @staticmethod
    def _uses_intel_gpu(encoder_params_str: str) -> bool:
        """Whether the -vaapi_device in these parameters is an Intel GPU (Linux only)"""
        try:
            args = shlex.split(encoder_params_str)
            device = Path(args[args.index('-vaapi_device') + 1]).resolve().name  # can be a /dev/dri/by-path link
            return Path(f'/sys/class/drm/{device}/device/vendor').read_text().strip() == '0x8086'
        except (ValueError, IndexError, OSError):
            return False

    @staticmethod
    def _get_ffmpeg_version(ffmpeg_path: Union[Path, str]) -> Tuple[int, int, int]:
        """
        Gets the FFmpeg version as a tuple (major, minor, patch).
        """
        if FFmpegWriter._ffmpeg_version is not None:
            return FFmpegWriter._ffmpeg_version

        with FFmpegWriter._encoders_lock:
            if FFmpegWriter._ffmpeg_version is not None:
                return FFmpegWriter._ffmpeg_version

            try:
                result = subprocess.check_output(
                    [ffmpeg_path, '-version'],
                    stderr=subprocess.STDOUT
                ).decode('utf-8')

                # Parse version from first line, e.g., "ffmpeg version 8.0.1-full_build ..."
                match = re.search(r'ffmpeg version n?(\d+)\.(\d+)(?:\.(\d+))?', result)
                if match:
                    major = int(match.group(1))
                    minor = int(match.group(2))
                    patch = int(match.group(3)) if match.group(3) else 0
                    FFmpegWriter._ffmpeg_version = (major, minor, patch)
                    logger.debug(f"Detected FFmpeg version: {major}.{minor}.{patch}")
                else:
                    # Dev builds have no version number
                    logger.warning("Could not parse FFmpeg version (dev build?), assuming a recent one.")
                    FFmpegWriter._ffmpeg_version = (99, 0, 0)

                return FFmpegWriter._ffmpeg_version

            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logger.error(f"Could not query FFmpeg version: {e}")
                FFmpegWriter._ffmpeg_version = (6, 0, 0)
                return FFmpegWriter._ffmpeg_version

    @staticmethod
    def _get_available_encoders(ffmpeg_path: Union[Path, str]) -> set:
        """
        Gets a set of all available encoders from the ffmpeg executable.
        Results are cached in the class to avoid repeated calls to the subprocess from multiple threads.
        """

        if FFmpegWriter._available_encoders is not None:
            return FFmpegWriter._available_encoders

        with FFmpegWriter._encoders_lock:
            # Double-check in case another thread just populated it
            if FFmpegWriter._available_encoders is not None:
                return FFmpegWriter._available_encoders

            logger.debug("Querying FFmpeg for available encoders...")
            try:
                result = subprocess.check_output(
                    [ffmpeg_path, '-hide_banner', '-encoders'],
                    stderr=subprocess.STDOUT
                ).decode('utf-8')

                encoders = set()
                # Output of ffmpeg -encoders:
                # Line format is like: ' V..... h264_nvenc   NVIDIA NVENC H.264 encoder (codec h264)'
                for line in result.splitlines():
                    if "Encoders:" in line:
                        continue  # Skip header

                    parts = line.strip().split()
                    if len(parts) > 1 and parts[0].startswith('V'):  # 'V' means video encoder
                        encoders.add(parts[1])

                FFmpegWriter._available_encoders = encoders

                logger.debug(f"Found encoders: {FFmpegWriter._available_encoders}")

                return FFmpegWriter._available_encoders

            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logger.error(f"Could not query FFmpeg for encoders: {e}")

                FFmpegWriter._available_encoders = set()  # cache failure

                return FFmpegWriter._available_encoders

    def _write_frame(self, frame: np.ndarray, frame_data: Dict[str, Any]):

        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(memoryview(frame))

            except (IOError, BrokenPipeError) as e:

                # FFmpeg closes unexpectedly?
                logger.error(f"Failed to write to FFmpeg process for '{self.cam_name}': {e}")

                if self._stderr_tail:
                    logger.error("Last FFmpeg output:\n" + '\n'.join(self._stderr_tail))

                self.close()
                raise IOError("FFmpeg process terminated unexpectedly.") from e

    def close(self):
        super().close()

        if not self.proc:
            return

        # Close input pipe so FFmpeg knows stream is done
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            # Process might already be dead, which is fine
            pass

        # The remaining backlog can be large
        stall_timeout = 10.0
        hard_cap = 300.0
        poll_interval = 0.5

        start = time.monotonic()
        last_size = -1
        last_progress = start

        while True:
            try:
                self.proc.wait(timeout=poll_interval)
                break  # exited cleanly

            except subprocess.TimeoutExpired:
                pass

            now = time.monotonic()
            try:
                current_size = os.path.getsize(self.filepath)
            except OSError:
                current_size = -1

            if current_size != last_size:
                last_size = current_size
                last_progress = now

            if now - last_progress > stall_timeout or now - start > hard_cap:
                logger.warning(
                    f"FFmpeg process for {self.cam_name} stopped making progress during close. Forcing termination."
                )

                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=5)

                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()

                except Exception:
                    pass

                break

        self.proc = None