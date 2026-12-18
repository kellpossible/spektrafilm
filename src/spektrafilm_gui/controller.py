from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from qtpy import QtCore, QtWidgets

from spektrafilm_gui import controller_persistence as persistence_actions
from spektrafilm_gui import controller_profile_sync as profile_sync
from spektrafilm_gui import controller_runtime as runtime
from spektrafilm_gui.controller_layers import (
    INPUT_LAYER_NAME,
    INPUT_PREVIEW_LAYER_NAME,
    ViewerLayerService,
)
from spektrafilm_gui.persistence import (
    clear_saved_default_gui_state,
    load_dialog_dir,
    load_dialog_extension,
    load_gui_state_from_path,
    save_default_gui_state,
    save_dialog_dir,
    save_dialog_extension,
    save_gui_state_to_path,
)
from spektrafilm_gui.state import PROJECT_DEFAULT_GUI_STATE, clone_gui_state, digest_after_selection, gui_state_from_params
from spektrafilm_gui.napari_layout import dialog_parent, reset_viewer_camera, set_canvas_background, set_status
from spektrafilm_gui.options import SavingBitDepths
from spektrafilm_gui.params_mapper import build_params_from_state
from spektrafilm_gui.state_bridge import apply_default_gui_state, apply_gui_state, collect_gui_state
from spektrafilm_gui.widgets import WidgetBundle

OUTPUT_FLOAT_DATA_KEY = 'pipeline_float_output'
OUTPUT_COLOR_SPACE_KEY = 'pipeline_output_color_space'
OUTPUT_CCTF_ENCODING_KEY = 'pipeline_output_cctf_encoding'
OUTPUT_DISPLAY_TRANSFORM_KEY = 'pipeline_use_display_transform'
PROFILE_SYNC_FIELDS = profile_sync.PROFILE_SYNC_FIELDS
OUTPUT_DIALOG_KEY = 'save_output'
if TYPE_CHECKING:
    import napari
    from napari.layers import Image as NapariImageLayer


QThreadPool = getattr(QtCore, 'QThreadPool')
QTimer = getattr(QtCore, 'QTimer')
QFileDialog = QtWidgets.QFileDialog
QMessageBox = QtWidgets.QMessageBox
SimulationRequest = runtime.SimulationRequest
SimulationResult = runtime.SimulationResult
SimulationCancelled = runtime.SimulationCancelled
STARTUP_PREVIEW_ASPECT_RATIO = (3, 2)

_RAW_EXTENSIONS = frozenset({
    '3fr', 'ari', 'arw', 'bay', 'braw', 'cap', 'cr2', 'cr3', 'crw',
    'dcr', 'dcs', 'dng', 'drf', 'eip', 'erf', 'fff', 'gpr', 'iiq',
    'k25', 'kdc', 'mdc', 'mef', 'mos', 'mrw', 'nef', 'nrw', 'obm',
    'orf', 'pef', 'ptx', 'pxn', 'r3d', 'raf', 'raw', 'rw2', 'rwl',
    'rwz', 'sr2', 'srf', 'srw', 'x3f',
})


def _next_available_path(path: Path) -> Path:
    """Return *path* if it doesn't exist, otherwise append _01, _02, ... to the stem."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter:02d}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


class _DirMemoryDialog:
    """Wraps QFileDialog to open in the last-used directory via QSettings."""

    def __init__(self, key: str) -> None:
        self._key = key

    def get_save_file_name(self, parent, title, filename, file_filter, selected_filter=''):
        last_dir = load_dialog_dir(self._key)
        initial = Path(last_dir) / Path(filename).name if last_dir else Path(filename)
        initial = _next_available_path(initial)
        path, fmt = QFileDialog.getSaveFileName(parent, title, str(initial), file_filter, selected_filter)
        if path:
            save_dialog_dir(self._key, str(Path(path).parent))
        return path, fmt

    def get_open_file_name(self, parent, title, _initial, file_filter):
        path, fmt = QFileDialog.getOpenFileName(
            parent, title, load_dialog_dir(self._key), file_filter
        )
        if path:
            save_dialog_dir(self._key, str(Path(path).parent))
        return path, fmt


class _LazyModuleProxy:
    def __init__(self, loader):
        self._loader = loader
        self._module = None

    def _load(self):
        if self._module is None:
            self._module = self._loader()
        return self._module

    def __getattr__(self, name: str):
        return getattr(self._load(), name)


def _import_colour_module():
    return import_module('colour')


def _import_pil_image_module():
    return import_module('PIL.Image')


def _import_imagecms_module():
    return import_module('PIL.ImageCms')


def runtime_simulator(*args, **kwargs):
    return import_module('spektrafilm.runtime.api').Simulator(*args, **kwargs)


def digest_params(*args, **kwargs):
    return import_module('spektrafilm.runtime.api').digest_params(*args, **kwargs)


def load_image_oiio(*args, **kwargs):
    return import_module('spektrafilm.utils.io').load_image_oiio(*args, **kwargs)


def save_image(*args, **kwargs):
    return import_module('spektrafilm.utils.io').save_image(*args, **kwargs)


def output_formats():
    return import_module('spektrafilm.utils.io').OUTPUT_FORMATS


def describe_output(*args, **kwargs):
    return import_module('spektrafilm.utils.io').describe_output(*args, **kwargs)


def _file_filter(output_format) -> str:
    patterns = ' '.join(f'*.{extension}' for extension in output_format.extensions)
    return f'{output_format.name} ({patterns})'


def save_image_with_metadata(
    filepath,
    image_data,
    *,
    provenance,
    color_space,
    cctf_encoded,
    save_image,
    bit_depth=None,
    quality=None,
):
    image_metadata = import_module('spektrafilm.utils.image_metadata')
    process = None
    if provenance.film_stock is not None:
        process = image_metadata.FilmProcess(film_stock=provenance.film_stock, print_paper=provenance.print_paper)
    metadata = image_metadata.OutputMetadata(
        source_path=provenance.source_path,
        source_is_oriented=provenance.source_is_raw,
        color_space=color_space,
        cctf_encoded=cctf_encoded,
        process=process,
    )
    return image_metadata.save_image_with_metadata(
        filepath,
        image_data,
        metadata,
        save_image=save_image,
        bit_depth=bit_depth,
        quality=quality,
    )


def load_and_process_raw_file(*args, **kwargs):
    return import_module('spektrafilm.utils.raw_file_processor').load_and_process_raw_file(*args, **kwargs)


def resize_for_preview(*args, **kwargs):
    return import_module('spektrafilm.utils.preview').resize_for_preview(*args, **kwargs)


colour = _LazyModuleProxy(_import_colour_module)
PILImage = _LazyModuleProxy(_import_pil_image_module)
ImageCms = _LazyModuleProxy(_import_imagecms_module)


@dataclass(frozen=True, slots=True)
class OutputProvenance:
    """Where an output image came from: its source file and simulated process."""

    source_path: str | None = None
    source_is_raw: bool = False
    film_stock: str | None = None
    print_paper: str | None = None


def _scan_settings(state):
    """The settings that decide the pixels of a scan.

    States with equal scan settings give the same scan, up to the randomness
    of grain. Settings of the display and of the saved file are set aside; a
    setting left in by mistake only costs a scan that was not needed.
    """
    settings = clone_gui_state(state)
    simulation = settings.simulation
    simulation.saving_color_space = ''
    simulation.saving_cctf_encoding = False
    simulation.saving_bit_depth = ''
    simulation.saving_quality = 0
    simulation.auto_preview = False
    display = settings.display
    display.use_display_transform = False
    display.gray_18_canvas = False
    display.white_padding = 0.0
    display.output_interpolation = ''
    return settings


class GuiController:
    def __init__(self, *, viewer: napari.Viewer, widgets: WidgetBundle):
        self._viewer = viewer
        self._widgets = widgets
        self._layers = ViewerLayerService(
            viewer=viewer,
            output_float_data_key=OUTPUT_FLOAT_DATA_KEY,
            output_color_space_key=OUTPUT_COLOR_SPACE_KEY,
            output_cctf_encoding_key=OUTPUT_CCTF_ENCODING_KEY,
            output_display_transform_key=OUTPUT_DISPLAY_TRANSFORM_KEY,
        )
        self._thread_pool = QThreadPool.globalInstance()
        self._active_simulation_worker: runtime.SimulationWorker | None = None
        self._active_simulation_label: str | None = None
        self._runtime_simulator = None
        self._next_runtime_digest_applies_stock_specifics = True
        self._current_input_image: np.ndarray | None = None
        self._current_preview_image: np.ndarray | None = None
        self._auto_preview_scheduled = False
        self._pending_auto_preview = False
        self._active_simulation_reports_status = True
        self._current_input_path: str | None = None
        self._current_input_is_raw = False
        self._active_simulation_provenance = OutputProvenance()
        self._output_provenance = OutputProvenance()
        # Settings and input of the scan being computed, if it is a scan.
        self._active_scan_settings = None
        self._active_scan_input: np.ndarray | None = None
        # Settings of the scan in the output layer. None when the output is a
        # preview, or a scan of an input that has been replaced since.
        self._output_scan_settings = None
        # File and settings of a save waiting for its scan to finish.
        self._pending_save: tuple[str, object] | None = None
        # The state the application starts with, which the reset buttons of the controls go back to.
        self._default_gui_state = None

    def show_startup_placeholder(self) -> None:
        if self._white_border_layer() is not None:
            return

        state = collect_gui_state(widgets=self._widgets)
        preview_height = max(int(state.display.preview_max_size), 1)
        preview_width = max(
            int(round(preview_height * STARTUP_PREVIEW_ASPECT_RATIO[1] / STARTUP_PREVIEW_ASPECT_RATIO[0])),
            1,
        )
        placeholder_preview = np.zeros((preview_height, preview_width, 3), dtype=np.uint8)
        self._layers.set_or_add_input_preview_layer(
            placeholder_preview,
            watermark_source_size=(preview_height, preview_width),
            white_padding=state.display.white_padding,
            hide_output=True,
            set_active=True,
        )
        self._home_input_stack()

    def load_input_image(self, path: str) -> None:
        image = load_image_oiio(path)[..., :3]
        self._current_input_path = path
        self._current_input_is_raw = False
        self._set_or_add_input_stack(image)
        self._request_auto_preview_if_enabled()

    def load_raw_image(self, path: str) -> None:
        gui_state = collect_gui_state(widgets=self._widgets)
        set_status(self._viewer, "Loading raw...", timeout_ms=0)
        lens_info: dict[str, str] = {}
        try:
            image = load_and_process_raw_file(
                path,
                white_balance=gui_state.load_raw.white_balance,
                temperature=gui_state.load_raw.temperature,
                tint=gui_state.load_raw.tint,
                lens_correction=gui_state.load_raw.lens_correction,
                output_colorspace=gui_state.input_image.input_color_space,
                output_cctf_encoding=gui_state.input_image.apply_cctf_decoding,
                lens_info_out=lens_info,
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(dialog_parent(self._viewer), 'Load raw', f'Failed to load RAW image.\n\n{exc}')
            set_status(self._viewer, 'Load raw failed')
            return

        self._current_input_path = path
        self._current_input_is_raw = True
        self._set_or_add_input_stack(image)

        lens_summary = lens_info.get('summary')
        if lens_summary:
            set_status(
                self._viewer,
                f"Loaded raw and applied lens correction: {lens_summary}",
            )
        elif gui_state.load_raw.lens_correction:
            set_status(self._viewer, "Loaded raw, lens correction not applied")
        else:
            set_status(self._viewer, "Loaded raw")
        self._request_auto_preview_if_enabled()

    def load_dropped_file(self, path: str) -> None:
        ext = Path(path).suffix.lstrip('.').lower()
        if ext in _RAW_EXTENSIONS:
            self._widgets.load_raw.set_path(path)
            self.load_raw_image(path)
        else:
            self._widgets.filepicker.set_path(path)
            self.load_input_image(path)

    def refresh_preview_cache(self, *_args) -> None:
        input_image = self._current_input_image
        if input_image is None:
            return
        self._update_preview_cache(
            input_image,
            home_input_stack=False,
            hide_output=False,
        )

    def apply_profile_defaults(self, _selected_value: str) -> None:
        state = collect_gui_state(widgets=self._widgets)
        if not state.simulation.film_stock or not state.simulation.print_paper:
            return

        params = build_params_from_state(state)
        synced_state = gui_state_from_params(
            digest_after_selection(params),
            film_stock=state.simulation.film_stock,
            print_paper=state.simulation.print_paper,
        )
        self._apply_profile_sync_state(synced_state)
        self._next_runtime_digest_applies_stock_specifics = True
        self._output_scan_settings = None
        self._refresh_profile_defaults()

    def set_default_gui_state(self, state) -> None:
        """Set the state the reset buttons of the controls go back to.

        ``state`` is expected to be the one shown in the controls.
        """
        self._default_gui_state = clone_gui_state(state)
        apply_default_gui_state(self._default_gui_state, widgets=self._widgets)

    def _refresh_profile_defaults(self) -> None:
        """Point the reset buttons at the defaults of the selected film and paper.

        Some settings are set by the profiles. For those the default is what the
        default state becomes when the selected profiles are applied to it.
        """
        base = self._default_gui_state
        if base is None:
            return

        simulation = collect_gui_state(widgets=self._widgets).simulation
        film_stock, print_paper = simulation.film_stock, simulation.print_paper
        defaults = base
        if (film_stock, print_paper) != (base.simulation.film_stock, base.simulation.print_paper):
            selected = clone_gui_state(base)
            selected.simulation.film_stock = film_stock
            selected.simulation.print_paper = print_paper
            synced = gui_state_from_params(
                digest_after_selection(build_params_from_state(selected)),
                film_stock=film_stock,
                print_paper=print_paper,
            )
            defaults = clone_gui_state(base)
            for section_name, field_names in PROFILE_SYNC_FIELDS.items():
                for field_name in field_names:
                    # The profile selectors themselves go back to the default profiles.
                    if section_name == 'simulation' and field_name in ('film_stock', 'print_paper'):
                        continue
                    setattr(getattr(defaults, section_name), field_name, getattr(getattr(synced, section_name), field_name))
        apply_default_gui_state(defaults, widgets=self._widgets)

    def apply_film_profile_defaults(self, film_stock: str) -> None:
        self.apply_profile_defaults(film_stock)

    def _apply_profile_sync_state(self, synced_state) -> None:
        profile_sync.apply_profile_sync_state(
            widgets=self._widgets,
            synced_state=synced_state,
            profile_sync_fields=PROFILE_SYNC_FIELDS,
        )

    def run_preview(self) -> None:
        self._run_preview(report_status=True)

    def _run_preview(self, *, report_status: bool) -> None:
        self._start_simulation(
            source_layer_name=INPUT_PREVIEW_LAYER_NAME,
            mode_label='Preview',
            report_status=report_status,
        )

    def run_scan(self) -> None:
        # While a scan runs its button cancels it.
        if self._active_simulation_label == 'Scan':
            self.cancel_simulation()
            return
        self._start_simulation(source_layer_name=INPUT_LAYER_NAME, mode_label='Scan')

    def cancel_simulation(self) -> bool:
        """Ask the running simulation to stop.

        Returns whether a simulation was asked to stop now: ``False`` when none
        is running or when it has been asked already.
        """
        worker = self._active_simulation_worker
        cancel = getattr(worker, 'cancel', None)
        if not callable(cancel) or getattr(worker, 'cancel_requested', False):
            return False

        cancel()
        mode_label = self._active_simulation_label or 'Simulation'
        set_status(self._viewer, f'Cancelling {mode_label.lower()}...', timeout_ms=0)
        # The request has been taken; the simulation stops at its next step.
        scan_button = getattr(getattr(self._widgets, 'simulation', None), 'scan_button', None)
        set_enabled = getattr(scan_button, 'setEnabled', None)
        if callable(set_enabled):
            set_enabled(False)
        return True

    def request_auto_preview(self, *_args) -> None:
        if self._auto_preview_scheduled:
            return
        self._auto_preview_scheduled = True
        QTimer.singleShot(0, self._run_scheduled_auto_preview)

    def _request_auto_preview_if_enabled(self) -> None:
        if not self._auto_preview_enabled() or self._current_preview_image is None:
            return
        self.request_auto_preview()

    def report_display_transform_status(self, enabled: bool) -> None:
        if enabled and not self.sync_display_transform_availability(report_status=True):
            return
        set_status(self._viewer, runtime.display_transform_status_message(enabled, imagecms_module=ImageCms))

    def set_gray_18_canvas_enabled(self, enabled: bool) -> None:
        set_canvas_background(self._viewer, gray_18_canvas=enabled)

    def set_output_interpolation_mode(self, mode: str) -> None:
        output_layer = self._output_layer()
        if output_layer is None:
            return
        self._layers.set_output_layer_interpolation(output_layer, mode)

    def sync_display_transform_availability(self, *, report_status: bool) -> bool:
        if runtime.display_profile_available(imagecms_module=ImageCms):
            return True

        self._set_display_transform_checked(False)
        if report_status:
            set_status(self._viewer, 'Display transform unavailable: no display profile detected, disabled')
        return False

    def save_output_layer(self) -> None:
        """Save a full-resolution scan made with the current settings.

        The scan in the output layer is saved when it is up to date. Otherwise,
        for instance when the output is a preview, the scan is computed first.
        """
        if self._active_simulation_worker is not None:
            set_status(self._viewer, 'Simulation already running')
            return
        if self._current_input_image is None:
            QMessageBox.warning(dialog_parent(self._viewer), 'Save output', 'Load an input image before saving.')
            return

        filepath = self._ask_output_path()
        if not filepath:
            return

        gui_state = collect_gui_state(widgets=self._widgets)
        if self._output_is_current_scan(gui_state):
            self._save_output(filepath, gui_state)
            return

        self._pending_save = (filepath, gui_state)
        if not self._start_simulation(source_layer_name=INPUT_LAYER_NAME, mode_label='Scan'):
            self._pending_save = None
            return
        set_status(self._viewer, 'Scanning at full resolution before saving...', timeout_ms=0)

    def _output_is_current_scan(self, gui_state) -> bool:
        return (
            self._output_scan_settings is not None
            and self._output_layer_float_data() is not None
            and self._output_scan_settings == _scan_settings(gui_state)
        )

    def _save_output(self, filepath: str, gui_state) -> None:
        """Write the output layer to ``filepath`` with the saving settings of ``gui_state``."""
        output_layer = self._output_layer()
        if output_layer is None:
            return

        float_image_data = self._output_layer_float_data()
        if float_image_data is None:
            image_data = runtime.normalized_image_data(np.asarray(output_layer.data)[..., :3])
        else:
            image_data = np.asarray(float_image_data)[..., :3]

        source_color_space, source_cctf_encoding = self._output_layer_render_settings(
            default_color_space=gui_state.simulation.output_color_space,
            default_cctf_encoding=True,
        )
        saving_color_space = gui_state.simulation.saving_color_space
        saving_cctf_encoding = gui_state.simulation.saving_cctf_encoding
        if source_color_space != saving_color_space:
            image_data = colour.RGB_to_RGB(
                image_data,
                source_color_space,
                saving_color_space,
                apply_cctf_decoding=source_cctf_encoding,
                apply_cctf_encoding=saving_cctf_encoding,
            )
        elif source_cctf_encoding != saving_cctf_encoding:
            image_data = colour.RGB_to_RGB(
                image_data,
                source_color_space,
                saving_color_space,
                apply_cctf_decoding=source_cctf_encoding,
                apply_cctf_encoding=saving_cctf_encoding,
            )
        bit_depth = SavingBitDepths(gui_state.simulation.saving_bit_depth).bits
        quality = gui_state.simulation.saving_quality
        try:
            # Formats store the nearest bit depth they can, so say what was written.
            description = describe_output(filepath, bit_depth, quality)
            metadata_warnings = save_image_with_metadata(
                filepath,
                image_data,
                provenance=self._output_provenance,
                color_space=saving_color_space,
                cctf_encoded=saving_cctf_encoding,
                save_image=save_image,
                bit_depth=bit_depth,
                quality=quality,
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(dialog_parent(self._viewer), 'Save output', f'Failed to save output image.\n\n{exc}')
            return

        status = f'Saved output image to {filepath} as {description}'
        if metadata_warnings:
            status += f' ({"; ".join(metadata_warnings)})'
        set_status(self._viewer, status)

    def _ask_output_path(self) -> str:
        """Ask where to save the output. The file format follows the extension."""
        formats = output_formats()
        format_by_extension = {extension: output_format for output_format in formats for extension in output_format.extensions}

        extension = load_dialog_extension(OUTPUT_DIALOG_KEY)
        if extension not in format_by_extension:
            extension = 'jpeg' if self._current_input_path else 'png'
        offered_format = format_by_extension[extension]
        stem = Path(self._current_input_path).stem if self._current_input_path else 'output'
        # One filter per format, so that the dialog offers a choice of format.
        filepath, selected_filter = _DirMemoryDialog(OUTPUT_DIALOG_KEY).get_save_file_name(
            dialog_parent(self._viewer),
            'Save output image',
            f'{stem}.{extension}',
            ';;'.join(_file_filter(output_format) for output_format in formats),
            _file_filter(offered_format),
        )
        if not filepath:
            return ''

        # Dialogs differ in whether the file name follows the chosen format.
        chosen_format = next(
            (output_format for output_format in formats if _file_filter(output_format) == selected_filter),
            offered_format,
        )
        path = Path(filepath)
        saved_extension = path.suffix.lstrip('.').lower()
        if not saved_extension:
            path = Path(f'{filepath}.{chosen_format.extensions[0]}')
        elif (
            chosen_format is not offered_format
            and saved_extension in format_by_extension
            and saved_extension not in chosen_format.extensions
        ):
            # Another format was chosen but the name kept its extension.
            path = path.with_suffix(f'.{chosen_format.extensions[0]}')
        if path != Path(filepath):
            # The dialog has not asked about replacing this file.
            filepath = str(_next_available_path(path))
            saved_extension = chosen_format.extensions[0]

        if saved_extension in format_by_extension:
            save_dialog_extension(OUTPUT_DIALOG_KEY, saved_extension)
        return filepath

    def save_current_as_default(self) -> None:
        saved = persistence_actions.save_current_as_default(
            viewer=self._viewer,
            widgets=self._widgets,
            collect_gui_state_fn=collect_gui_state,
            save_default_gui_state_fn=save_default_gui_state,
            set_status_fn=set_status,
            dialog_parent_fn=dialog_parent,
            message_box=QMessageBox,
        )
        if saved:
            self.set_default_gui_state(collect_gui_state(widgets=self._widgets))

    def save_current_state_to_file(self) -> None:
        persistence_actions.save_current_state_to_file(
            viewer=self._viewer,
            widgets=self._widgets,
            file_dialog=_DirMemoryDialog('gui_state'),
            collect_gui_state_fn=collect_gui_state,
            save_gui_state_to_path_fn=save_gui_state_to_path,
            set_status_fn=set_status,
            dialog_parent_fn=dialog_parent,
            message_box=QMessageBox,
        )

    def load_state_from_file(self) -> None:
        loaded = persistence_actions.load_state_from_file(
            viewer=self._viewer,
            widgets=self._widgets,
            file_dialog=_DirMemoryDialog('gui_state'),
            load_gui_state_from_path_fn=load_gui_state_from_path,
            apply_gui_state_fn=apply_gui_state,
            sync_canvas_background_fn=self._sync_canvas_background,
            set_status_fn=set_status,
            dialog_parent_fn=dialog_parent,
            message_box=QMessageBox,
        )
        if loaded:
            # The loaded state may select other profiles.
            self._refresh_profile_defaults()

    def restore_factory_default(self) -> None:
        restored = persistence_actions.restore_factory_default(
            viewer=self._viewer,
            widgets=self._widgets,
            project_default_gui_state=PROJECT_DEFAULT_GUI_STATE,
            clear_saved_default_gui_state_fn=clear_saved_default_gui_state,
            apply_gui_state_fn=apply_gui_state,
            sync_canvas_background_fn=self._sync_canvas_background,
            set_status_fn=set_status,
            dialog_parent_fn=dialog_parent,
            message_box=QMessageBox,
        )
        if restored:
            self.set_default_gui_state(PROJECT_DEFAULT_GUI_STATE)

    def _preview_input_layer(self) -> NapariImageLayer | None:
        return self._layers.preview_input_layer()

    def _white_border_layer(self) -> NapariImageLayer | None:
        return self._layers.white_border_layer()

    def _set_or_add_output_layer(
        self,
        image: np.ndarray,
        *,
        float_image: np.ndarray,
        output_color_space: str,
        output_cctf_encoding: bool,
        use_display_transform: bool,
    ) -> None:
        self._layers.set_or_add_output_layer(
            image,
            float_image=float_image,
            output_color_space=output_color_space,
            output_cctf_encoding=output_cctf_encoding,
            use_display_transform=use_display_transform,
            output_interpolation_mode=self._output_interpolation_mode(),
        )

    def _set_or_add_input_stack(
        self,
        image: np.ndarray,
    ) -> None:
        self._update_preview_cache(
            image,
            home_input_stack=True,
            hide_output=True,
        )

    def _update_preview_cache(
        self,
        image: np.ndarray,
        *,
        home_input_stack: bool,
        hide_output: bool,
    ) -> None:
        state = collect_gui_state(widgets=self._widgets)
        preview_image = self._resize_for_preview(image, max_size=state.display.preview_max_size)
        preview_display_image = self._prepare_input_color_preview_image(
            preview_image,
            input_color_space=state.input_image.input_color_space,
            apply_cctf_decoding=state.input_image.apply_cctf_decoding,
        )
        if image is not self._current_input_image:
            self._output_scan_settings = None
        self._current_input_image = image
        self._current_preview_image = preview_image
        self._layers.set_or_add_input_preview_layer(
            preview_display_image,
            watermark_source_size=tuple(int(dimension) for dimension in image.shape[:2]),
            white_padding=state.display.white_padding,
            hide_output=hide_output,
            set_active=home_input_stack or self._output_layer() is None,
        )
        if home_input_stack:
            self._home_input_stack()

    def _sync_white_border(self, *, white_padding: float) -> None:
        self._layers.sync_white_border(white_padding=white_padding)

    def _home_input_stack(self) -> None:
        if self._white_border_layer() is None:
            return
        reset_viewer_camera(self._viewer)
        self._set_active_layer(self._white_border_layer())

    def _simulation_input_image(self, *, source_layer_name: str) -> np.ndarray | None:
        if source_layer_name == INPUT_PREVIEW_LAYER_NAME:
            return self._current_preview_image
        if source_layer_name == INPUT_LAYER_NAME:
            return self._current_input_image
        return None

    def _auto_preview_enabled(self) -> bool:
        simulation_section = getattr(self._widgets, 'simulation', None)
        auto_preview_value = getattr(simulation_section, 'auto_preview_value', None)
        return bool(auto_preview_value()) if callable(auto_preview_value) else False

    def _run_scheduled_auto_preview(self) -> None:
        self._auto_preview_scheduled = False
        if not self._auto_preview_enabled() or self._current_preview_image is None:
            self._pending_auto_preview = False
            return
        if self._active_simulation_worker is not None:
            self._pending_auto_preview = True
            return
        self._run_preview(report_status=False)

    def _replay_pending_auto_preview(self) -> None:
        if not self._pending_auto_preview:
            return
        self._pending_auto_preview = False
        self.request_auto_preview()

    def _output_layer(self) -> NapariImageLayer | None:
        return self._layers.output_layer()

    def _set_active_layer(self, layer: NapariImageLayer | None) -> None:
        self._layers.set_active_layer(layer)

    def _output_layer_float_data(self) -> np.ndarray | None:
        output_layer = self._output_layer()
        if output_layer is None:
            return None
        float_data = output_layer.metadata.get(OUTPUT_FLOAT_DATA_KEY)
        if float_data is None:
            return None
        return np.asarray(float_data)

    def _output_layer_render_settings(
        self,
        *,
        default_color_space: str,
        default_cctf_encoding: bool,
    ) -> tuple[str, bool]:
        output_layer = self._output_layer()
        if output_layer is None:
            return default_color_space, default_cctf_encoding
        color_space = output_layer.metadata.get(OUTPUT_COLOR_SPACE_KEY, default_color_space)
        cctf_encoding = output_layer.metadata.get(OUTPUT_CCTF_ENCODING_KEY, default_cctf_encoding)
        return str(color_space), bool(cctf_encoding)

    def _output_interpolation_mode(self) -> str:
        display_section = getattr(self._widgets, 'display', None)
        editor = getattr(display_section, 'output_interpolation', None)
        value = getattr(editor, 'value', None)
        if isinstance(value, str) and value:
            return value
        current_text = getattr(editor, 'currentText', None)
        if callable(current_text):
            text = current_text()
            if isinstance(text, str) and text:
                return text
        return 'spline36'

    @staticmethod
    def _resize_for_preview(image_data: np.ndarray, *, max_size: int) -> np.ndarray:
        return resize_for_preview(image_data, max_size)

    @staticmethod
    def _prepare_input_color_preview_image(
        image_data: np.ndarray,
        *,
        input_color_space: str,
        apply_cctf_decoding: bool,
    ) -> np.ndarray:
        return runtime.prepare_input_color_preview_image(
            image_data,
            input_color_space=input_color_space,
            apply_cctf_decoding=apply_cctf_decoding,
            colour_module=colour,
        )

    @staticmethod
    def _prepare_output_display_image(
        image_data: np.ndarray,
        *,
        output_color_space: str,
        use_display_transform: bool,
        padding_pixels: float = 0.0,
    ) -> tuple[np.ndarray, str]:
        return runtime.prepare_output_display_image(
            image_data,
            output_color_space=output_color_space,
            use_display_transform=use_display_transform,
            padding_pixels=padding_pixels,
            imagecms_module=ImageCms,
            colour_module=colour,
            pil_image_module=PILImage,
        )

    def _process_image_with_runtime(self, image_data: np.ndarray, params) -> np.ndarray:
        apply_stocks_specifics = (
            self._runtime_simulator is None
            or self._next_runtime_digest_applies_stock_specifics
        )
        digested_params = digest_params(
            params,
            apply_stocks_specifics=apply_stocks_specifics,
        )
        try:
            if self._runtime_simulator is None:
                self._runtime_simulator = runtime_simulator(digested_params)
            else:
                self._runtime_simulator.update_params(digested_params)
            self._next_runtime_digest_applies_stock_specifics = False
            return self._runtime_simulator.process(image_data)
        except SimulationCancelled:
            # Nothing went wrong, so the simulator stays. A new one would apply the
            # specifics of the film stock again, over settings edited since.
            raise
        except Exception:
            self._runtime_simulator = None
            raise

    def _set_display_transform_checked(self, enabled: bool) -> None:
        display_section = getattr(self._widgets, 'display', None)
        toggle = getattr(display_section, 'use_display_transform', None)
        if toggle is None:
            return

        block_signals = getattr(toggle, 'blockSignals', None)
        set_checked = getattr(toggle, 'setChecked', None)
        if not callable(set_checked):
            return

        previous_block_state = None
        if callable(block_signals):
            previous_block_state = block_signals(True)
        try:
            set_checked(enabled)
        finally:
            if callable(block_signals):
                block_signals(bool(previous_block_state))

    def _sync_canvas_background(self) -> None:
        display_section = getattr(self._widgets, 'display', None)
        toggle = getattr(display_section, 'gray_18_canvas', None)
        is_checked = getattr(toggle, 'isChecked', None)
        self.set_gray_18_canvas_enabled(bool(is_checked()) if callable(is_checked) else False)

    def _provenance_for_state(self, state) -> OutputProvenance:
        """Describe an output simulated now from the current input and ``state``."""
        simulation = state.simulation
        return OutputProvenance(
            source_path=self._current_input_path,
            source_is_raw=self._current_input_is_raw,
            film_stock=simulation.film_stock,
            print_paper=None if simulation.scan_film else simulation.print_paper,
        )

    def _execute_simulation_request(self, request: SimulationRequest) -> SimulationResult:
        return runtime.execute_simulation_request(
            request,
            run_simulation_fn=self._process_image_with_runtime,
            prepare_output_display_image_fn=self._prepare_output_display_image,
        )

    @staticmethod
    def _configure_simulation_params(params, *, source_layer_name: str):
        settings = getattr(params, 'settings', None)
        if settings is not None and hasattr(settings, 'preview_mode'):
            settings.preview_mode = source_layer_name == INPUT_PREVIEW_LAYER_NAME
        return params

    def _start_simulation(self, *, source_layer_name: str, mode_label: str, report_status: bool = True) -> bool:
        """Start a simulation in the background. Returns whether it was started."""
        if self._active_simulation_worker is not None:
            set_status(self._viewer, 'Simulation already running')
            return False

        image_data = self._simulation_input_image(source_layer_name=source_layer_name)
        if image_data is None:
            QMessageBox.warning(dialog_parent(self._viewer), 'Run simulation', 'Load an input image before running the simulation.')
            return False

        state = collect_gui_state(widgets=self._widgets)
        is_scan = source_layer_name == INPUT_LAYER_NAME
        self._active_scan_settings = _scan_settings(state) if is_scan else None
        self._active_scan_input = image_data if is_scan else None
        self._sync_white_border(white_padding=state.display.white_padding)
        params = self._configure_simulation_params(
            build_params_from_state(state),
            source_layer_name=source_layer_name,
        )

        image = np.double(image_data)
        request = SimulationRequest(
            mode_label=mode_label,
            image=image,
            params=params,
            output_color_space=state.simulation.output_color_space,
            use_display_transform=state.display.use_display_transform,
        )

        self._active_simulation_provenance = self._provenance_for_state(state)
        worker = runtime.SimulationWorker(request, execute_request=self._execute_simulation_request)
        worker.signals.finished.connect(self._on_simulation_finished)
        worker.signals.failed.connect(self._on_simulation_failed)
        worker.signals.cancelled.connect(self._on_simulation_cancelled)
        self._active_simulation_worker = worker
        self._active_simulation_label = mode_label
        self._active_simulation_reports_status = report_status
        self._set_simulation_controls_enabled(False)
        if report_status:
            set_status(self._viewer, f'Computing {mode_label.lower()}...', timeout_ms=0)
        self._thread_pool.start(worker)
        return True

    def _on_simulation_finished(self, result: SimulationResult) -> None:
        report_status = self._active_simulation_reports_status
        self._active_simulation_worker = None
        self._active_simulation_label = None
        self._active_simulation_reports_status = True
        self._set_simulation_controls_enabled(True)
        self._output_provenance = self._active_simulation_provenance
        # A scan of an input that was replaced meanwhile is not a scan of the current one.
        scanned_current_input = self._active_scan_input is not None and self._active_scan_input is self._current_input_image
        self._output_scan_settings = self._active_scan_settings if scanned_current_input else None
        self._active_scan_settings = None
        self._active_scan_input = None
        pending_save, self._pending_save = self._pending_save, None
        self._set_or_add_output_layer(
            result.display_image,
            float_image=result.float_image,
            output_color_space=result.output_color_space,
            output_cctf_encoding=True,
            use_display_transform=result.use_display_transform,
        )
        if pending_save is not None:
            self._save_output(*pending_save)
        elif report_status:
            set_status(self._viewer, f'{result.mode_label} completed. {result.status_message}')
        self._replay_pending_auto_preview()

    def _on_simulation_failed(self, message: str) -> None:
        self._active_simulation_worker = None
        mode_label = self._active_simulation_label or 'Simulation'
        self._active_simulation_label = None
        self._active_simulation_reports_status = True
        self._active_scan_settings = None
        self._active_scan_input = None
        pending_save, self._pending_save = self._pending_save, None
        self._set_simulation_controls_enabled(True)
        QMessageBox.critical(dialog_parent(self._viewer), 'Run simulation', f'Simulation failed.\n\n{message}')
        set_status(self._viewer, f'{mode_label} failed' + (', output not saved' if pending_save is not None else ''))
        self._replay_pending_auto_preview()

    def _on_simulation_cancelled(self) -> None:
        self._active_simulation_worker = None
        mode_label = self._active_simulation_label or 'Simulation'
        self._active_simulation_label = None
        self._active_simulation_reports_status = True
        self._active_scan_settings = None
        self._active_scan_input = None
        pending_save, self._pending_save = self._pending_save, None
        self._set_simulation_controls_enabled(True)
        # The output layer keeps what it showed before.
        set_status(self._viewer, f'{mode_label} cancelled' + (', output not saved' if pending_save is not None else ''))
        self._replay_pending_auto_preview()

    def _set_simulation_controls_enabled(self, enabled: bool) -> None:
        simulation_section = getattr(self._widgets, 'simulation', None)
        if simulation_section is None:
            return
        for button_name in ('preview_button', 'scan_button', 'save_button'):
            button = getattr(simulation_section, button_name, None)
            set_enabled = getattr(button, 'setEnabled', None)
            if callable(set_enabled):
                set_enabled(enabled)
        # A scan takes long enough to be worth stopping: its button turns into the way to do so.
        self._set_scan_cancellable(not enabled and self._active_simulation_label == 'Scan')

    def _set_scan_cancellable(self, cancellable: bool) -> None:
        simulation_section = getattr(self._widgets, 'simulation', None)
        set_scan_cancellable = getattr(simulation_section, 'set_scan_cancellable', None)
        if callable(set_scan_cancellable):
            set_scan_cancellable(cancellable)

    def _run_simulation(self, *, source_layer_name: str) -> None:
        image_data = self._simulation_input_image(source_layer_name=source_layer_name)
        if image_data is None:
            QMessageBox.warning(dialog_parent(self._viewer), 'Run simulation', 'Load an input image before running the simulation.')
            return

        state = collect_gui_state(widgets=self._widgets)
        self._sync_white_border(white_padding=state.display.white_padding)
        params = self._configure_simulation_params(
            build_params_from_state(state),
            source_layer_name=source_layer_name,
        )

        image = np.double(image_data)
        scan = self._process_image_with_runtime(image, params)
        scan_display, display_status = self._prepare_output_display_image(
            scan,
            output_color_space=state.simulation.output_color_space,
            use_display_transform=state.display.use_display_transform,
        )
        self._output_provenance = self._provenance_for_state(state)
        self._output_scan_settings = None
        self._set_or_add_output_layer(
            scan_display,
            float_image=scan,
            output_color_space=state.simulation.output_color_space,
            output_cctf_encoding=True,
            use_display_transform=state.display.use_display_transform,
        )
        set_status(self._viewer, display_status)