"""Pipeline stages that keep the image on the GPU.

Each stage subclasses its CPU counterpart and replaces only the per-pixel and
spatial work with Metal kernels. Everything that does not depend on the image
(curves, matrices, LUTs, exposure and colour reference corrections) is still
computed by the inherited CPU code, so both backends share one definition of
the model. Stage methods accept numpy arrays or GPU images and return GPU
images; the pipeline copies the final result back.

Computation runs in float32, so results match the float64 CPU pipeline to a
tolerance rather than bit for bit. Grain and glare use their own random
streams and only match the CPU statistically.
"""

from __future__ import annotations

import colour
import numpy as np

from spektrafilm.config import STANDARD_OBSERVER_CMFS
from spektrafilm.gpu import ops
from spektrafilm.gpu.metal import GpuImage, get_context
from spektrafilm.model.couplers import (
    compute_density_curves_before_dir_couplers,
    compute_dir_couplers_matrix,
)
from spektrafilm.model.diffusion import apply_promist_filter
from spektrafilm.runtime.services.resize import ResizingService
from spektrafilm.runtime.stages import FilmingStage, PrintingStage, ScanningStage
from spektrafilm.utils.autoexposure import measure_autoexposure_ev
from spektrafilm.utils.spectral_upsampling import (
    hanatos2025_midgray_normalization,
    hanatos2025_rgb_to_xyz_matrix,
    mallett2019_matrices,
)
from spektrafilm.utils.timings import timeit

_HALATION_TRUNCATE = 7.0


def _decode_input_cctf(rgb: np.ndarray, color_space: str) -> np.ndarray:
    """Input transfer function decoding, as colour.RGB_to_XYZ / RGB_to_RGB apply it."""
    colourspace = colour.RGB_COLOURSPACES[color_space]
    if colourspace.cctf_decoding is None:
        return rgb
    with colour.utilities.domain_range_scale('ignore'):
        return colourspace.cctf_decoding(rgb)


def _output_transfer(color_space: str) -> int | None:
    """Kernel transfer function for a colour space, or None when only colour implements it."""
    encoding = colour.RGB_COLOURSPACES[color_space].cctf_encoding
    if encoding is colour.models.eotf_inverse_sRGB:
        return ops.TRANSFER_SRGB
    if encoding is None or encoding is colour.linear_function:
        return ops.TRANSFER_LINEAR
    return None


class MetalResizingService(ResizingService):
    """Crops on the CPU and upscales on the GPU, where the image then stays."""

    def _rescale(self, image: np.ndarray, factor: float):
        height, width = image.shape[:2]
        output_height, output_width = ops.rescaled_shape(height, width, factor)
        if not ops.can_upscale_cubic(height, width, output_height, output_width):
            # Scaling down filters the image first, which the kernel does not do.
            return super()._rescale(image, factor)
        ctx = get_context()
        # skimage clips the result to the range of the input
        clip_range = (np.nanmin(image), np.nanmax(image))
        return ops.upscale_cubic(ctx, ctx.upload(image), output_height, output_width, clip_range=clip_range)


_AUTO_EXPOSURE_PREVIEW_SIZE = 256  # as ResizingService.small_preview


class MetalFilmingStage(FilmingStage):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._auto_exposure_scale = 1.0
        self._uploaded_input = None  # (numpy image, its GPU copy) kept from auto_exposure for expose

    @timeit("_auto_exposure")
    def auto_exposure(self, image: np.ndarray) -> np.ndarray:
        """Measure the auto exposure; the gain is applied on the GPU by the next expose()."""
        self._auto_exposure_scale = 1.0
        self._uploaded_input = None
        if self._camera.auto_exposure:
            autoexposure_ev = measure_autoexposure_ev(
                self._small_preview(image),
                self._io.input_color_space,
                self._io.input_cctf_decoding,
                method=self._camera.auto_exposure_method,
            )
            self._auto_exposure_scale = 2 ** autoexposure_ev
        return image

    @timeit("_expose_film")
    def expose(self, image) -> GpuImage:
        ctx = get_context()
        pixel_size_um = self._resize_service.pixel_size_um
        input_scale, self._auto_exposure_scale = self._auto_exposure_scale, 1.0
        uploaded, self._uploaded_input = self._uploaded_input, None
        if uploaded is not None and uploaded[0] is image and not self._io.input_cctf_decoding:
            image = uploaded[1]
        del uploaded
        raw = self._rgb_to_film_raw_gpu(ctx, image, input_scale, 2 ** self._camera.exposure_compensation_ev)
        raw = ops.gaussian_blur(ctx, raw, self._camera.lens_blur_um / pixel_size_um)
        raw = self._apply_halation(ctx, raw, pixel_size_um)
        # the correction is a scalar, returned as a 1x1 array when it is active
        correction = self._color_reference_service.black_white_filming_exposure_correction()
        log_raw = ops.scaled_log10(ctx, raw, float(np.squeeze(correction)))
        ctx.flush()
        return log_raw

    @timeit("_develop_film")
    def develop(self, log_raw) -> GpuImage:
        ctx = get_context()
        log_raw = ctx.as_image(log_raw)
        pixel_size_um = self._resize_service.pixel_size_um
        log_exposure = np.asarray(self._film.data.log_exposure, dtype=np.float64)
        density_curves = np.asarray(self._film.data.density_curves)
        normalized_curves = density_curves - np.nanmin(density_curves, axis=0)
        gamma = np.broadcast_to(np.asarray(self._film_render.density_curve_gamma, dtype=np.float64), (3,))
        exposure_axis = log_exposure[:, None] / gamma[None, :]
        positive = self._film.info.type == 'positive'

        density = ops.interp_curves(ctx, log_raw, exposure_axis, normalized_curves)
        density = self._apply_dir_couplers(
            ctx, density, log_raw, exposure_axis, log_exposure, normalized_curves, pixel_size_um, positive
        )
        density = self._apply_grain(ctx, density, normalized_curves, pixel_size_um, positive)
        ctx.flush()
        return density

    # private methods

    def _small_preview(self, image: np.ndarray) -> np.ndarray:
        """GPU version of ResizingService.small_preview.

        The CPU version filters the whole image before picking the preview
        pixels; here only the picked pixels are filtered.
        """
        longest = max(image.shape[0:2])
        if longest <= _AUTO_EXPOSURE_PREVIEW_SIZE:
            return image
        ctx = get_context()
        uploaded = ctx.upload(image)
        self._uploaded_input = (image, uploaded)
        return ops.downscale_antialiased(ctx, uploaded, _AUTO_EXPOSURE_PREVIEW_SIZE / longest).to_numpy()

    def _rgb_to_film_raw_gpu(self, ctx, image, input_scale: float, raw_scale: float) -> GpuImage:
        """Film raw exposure of ``image * input_scale``, multiplied by ``raw_scale``."""
        color_space = self._io.input_color_space
        decode = self._io.input_cctf_decoding
        method = self._settings.rgb_to_raw_method
        reference_illuminant = self._film.info.reference_illuminant

        if isinstance(image, GpuImage):
            image = image.to_numpy() if decode else image
        else:
            image = np.asarray(image)
        if not isinstance(image, GpuImage):
            if image.shape[1] == 1 and method == "hanatos2025":
                # the CPU code integrates the spectrum of single pixels directly
                raw = self._rgb_to_film_raw(
                    image * input_scale, color_space=color_space, apply_cctf_decoding=decode
                )
                return ctx.upload(raw * raw_scale)
            if decode:
                # the input gain acts on encoded values, so it cannot be folded into the kernel
                image = _decode_input_cctf(image * input_scale, color_space)
                input_scale = 1.0
        rgb = ctx.as_image(image)
        exposure_scale = input_scale * raw_scale

        sensitivity = self._film_sensitivity()
        if method == "hanatos2025":
            normalization = hanatos2025_midgray_normalization(sensitivity, color_space, reference_illuminant)
            return ops.rgb_to_raw_hanatos(
                ctx,
                rgb,
                hanatos2025_rgb_to_xyz_matrix(color_space, reference_illuminant),
                self._lut_service.get_filming_tc_lut(sensitivity),
                scale=exposure_scale / normalization,
            )
        if method == "mallett2019":
            rgb_to_srgb, srgb_to_raw = mallett2019_matrices(sensitivity, color_space, reference_illuminant)
            return ops.matrix_transform(
                ctx, rgb, rgb_to_srgb, srgb_to_raw, scale=exposure_scale, clip_between=True
            )
        raise ValueError(f"Unsupported rgb_to_raw method: {method}")

    def _apply_halation(self, ctx, raw: GpuImage, pixel_size_um: float) -> GpuImage:
        """GPU version of spektrafilm.model.diffusion.apply_halation_um."""
        halation = self._film_render.halation
        if not halation.active:
            return raw
        passes = (
            (np.array(halation.strength, dtype=np.float64), np.array(halation.size_um) / pixel_size_um),
            (np.array(halation.scattering_strength, dtype=np.float64),
             np.array(halation.scattering_size_um) / pixel_size_um),
        )
        for strength, size_pixel in passes:
            active = strength > 0
            if not np.any(active):
                continue
            strength = np.where(active, strength, 0.0)
            blurred = ops.gaussian_blur(
                ctx, raw, np.where(active, size_pixel, 0.0), truncate=_HALATION_TRUNCATE
            )
            raw = ops.affine_combine(ctx, raw, blurred, a=1.0, b=strength, c=1.0 / (1.0 + strength))
        return raw

    def _apply_dir_couplers(self, ctx, density, log_raw, exposure_axis, log_exposure,
                            normalized_curves, pixel_size_um, positive) -> GpuImage:
        """GPU version of spektrafilm.model.couplers.apply_density_correction_dir_couplers."""
        dir_couplers = self._film_render.dir_couplers
        if not dir_couplers.active:
            return density
        couplers_matrix = compute_dir_couplers_matrix(
            dir_couplers.amount * np.array(dir_couplers.ratio_rgb),
            dir_couplers.diffusion_interlayer,
        )
        curves_before_couplers = compute_density_curves_before_dir_couplers(
            normalized_curves,
            log_exposure,
            couplers_matrix,
            dir_couplers.high_exposure_shift,
            positive=positive,
        )
        correction = ops.couplers_correction(
            ctx,
            density,
            couplers_matrix,
            np.nanmax(normalized_curves, axis=0),
            high_exposure_shift=dir_couplers.high_exposure_shift,
            positive=positive,
        )
        diffusion_size_pixel = dir_couplers.diffusion_size_um / pixel_size_um
        if diffusion_size_pixel > 0:
            correction = ops.gaussian_blur(ctx, correction, diffusion_size_pixel)
        return ops.interp_curves(ctx, log_raw, exposure_axis, curves_before_couplers, subtract=correction)

    def _apply_grain(self, ctx, density, normalized_curves, pixel_size_um, positive) -> GpuImage:
        """GPU version of spektrafilm.model.grain.apply_grain."""
        grain = self._film_render.grain
        if not grain.active:
            return density
        seed = ops.new_seed()
        if grain.sublayers_active:
            return self._apply_grain_sublayers(ctx, density, normalized_curves, pixel_size_um, positive, seed)
        return self._apply_grain_single_layer(ctx, density, normalized_curves, pixel_size_um, seed)

    def _apply_grain_single_layer(self, ctx, density, normalized_curves, pixel_size_um, seed) -> GpuImage:
        """GPU version of spektrafilm.model.grain.apply_grain_to_density."""
        grain = self._film_render.grain
        density_min = np.array(grain.density_min, dtype=np.float64)
        density_max = np.nanmax(normalized_curves, axis=0) + density_min
        particle_area_um2 = grain.agx_particle_area_um2 * np.array(grain.agx_particle_scale)
        particles = pixel_size_um ** 2 / particle_area_um2
        sub_layers = int(grain.n_sub_layers)
        if sub_layers > 1:
            particles = particles / sub_layers
        result = ops.grain_simple(
            ctx,
            density,
            density_min=density_min,
            density_max=density_max,
            particles=particles,
            uniformity=grain.uniformity,
            sub_layers=sub_layers,
            seed=seed,
        )
        if grain.blur > 0.4:
            result = ops.gaussian_blur(ctx, result, grain.blur)
        return result

    def _apply_grain_sublayers(self, ctx, density, normalized_curves, pixel_size_um, positive, seed) -> GpuImage:
        """GPU version of interp_density_cmy_layers + apply_grain_to_density_layers."""
        grain = self._film_render.grain
        curves_layers = np.asarray(self._film.data.density_curves_layers, dtype=np.float64)
        density_min = np.array(grain.density_min, dtype=np.float64)

        # layer constants, indexed [sublayer, channel]
        density_max_layers = np.nanmax(curves_layers, axis=0)
        density_max_fractions = density_max_layers / np.sum(density_max_layers, axis=0)[None, :]
        density_min_layers = density_max_fractions * density_min[None, :]
        density_max_layers = density_max_layers + density_min_layers
        particle_area_um2_layers = (
            grain.agx_particle_area_um2
            * np.array(grain.agx_particle_scale)[None, :]
            * np.array(grain.agx_particle_scale_layers)[:, None]
        )
        particles = pixel_size_um ** 2 * density_max_fractions / particle_area_um2_layers
        particle_density = density_max_layers / particles
        sign = -1.0 if positive else 1.0

        result = ctx.empty(density.height, density.width)
        for channel in range(3):
            layers = ops.grain_sublayers(
                ctx,
                density,
                channel,
                sign * normalized_curves[:, channel],
                curves_layers[:, :, channel],
                density_min=density_min_layers[:, channel],
                density_max=density_max_layers[:, channel],
                particles=particles[:, channel],
                uniformity=grain.uniformity[channel],
                seed=seed,
                sign=sign,
            )
            if grain.blur_dye_clouds_um > 0:
                layers = ops.gaussian_blur(
                    ctx, layers, grain.blur_dye_clouds_um * np.sqrt(particle_density[:, channel])
                )
            ops.sum_into_channel(ctx, layers, result, channel)

        result = self._apply_micro_structure(ctx, result, pixel_size_um, seed)
        result = ops.affine_combine(ctx, result, d=-density_min)
        if grain.blur > 0:
            result = ops.gaussian_blur(ctx, result, grain.blur)
        return result

    def _apply_micro_structure(self, ctx, density, pixel_size_um, seed) -> GpuImage:
        """GPU version of spektrafilm.model.grain.add_micro_structure."""
        micro_structure = self._film_render.grain.micro_structure
        blur_pixel = micro_structure[0] / pixel_size_um
        sigma = micro_structure[1] * 0.001 / pixel_size_um
        if not sigma > 0.05:
            return density
        clumping = ops.lognormal_noise(ctx, density.height, density.width, 1.0, sigma, seed=seed, stream=1)
        if blur_pixel > 0.4:
            clumping = ops.gaussian_blur(ctx, clumping, blur_pixel)
        return ops.multiply(ctx, density, clumping)


class MetalPrintingStage(PrintingStage):

    @timeit("_expose_print")
    def expose(self, cmy_film_density) -> GpuImage:
        ctx = get_context()
        cmy = ctx.as_image(cmy_film_density)
        self._update_print_black_white_references()

        if self._settings.use_enlarger_lut:
            data_min = -np.array(self._film_render.grain.density_min)
            data_max = np.nanmax(self._film.data.density_curves, axis=0)
            lut = self._lut_service.spectral_lut(
                self._film_cmy_to_print_log_raw, data_min, data_max, memory='enlarger'
            )
            log_raw = ops.apply_lut_3d(ctx, cmy, lut, data_min, data_max)
        else:
            sensitivity, print_illuminant, exposure_factor, raw_preflash = self._print_spectral_terms()
            log_raw = ops.spectral_transmission(
                ctx,
                cmy,
                self._film.data.channel_density,
                self._film.data.base_density,
                np.asarray(print_illuminant)[:, None] * sensitivity,
                scale=float(np.squeeze(exposure_factor)),
                offset=raw_preflash,
            )

        correction = self._color_reference_service.black_white_printing_exposure_correction()
        scale = self._enlarger.print_exposure * float(np.squeeze(correction))
        strength, spatial_scale, intensity = self._enlarger.diffusion_filter
        if strength <= 0 or spatial_scale <= 0 or intensity <= 0:
            log_raw = ops.scaled_log10(ctx, log_raw, scale, exp10_input=True)
        else:
            # the diffusion filter is a large non-separable convolution, done with the CPU FFT code
            raw = apply_promist_filter(
                ops.scaled_exp10(ctx, log_raw, scale).to_numpy(),
                strength,
                pixel_size_um=self._resize_service.pixel_size_um,
                spatial_scale=spatial_scale,
                intensity=intensity,
            )
            log_raw = ops.scaled_log10(ctx, ctx.upload(raw))
        ctx.flush()
        return log_raw

    @timeit("_develop_print")
    def develop(self, log_raw) -> GpuImage:
        ctx = get_context()
        log_exposure = np.asarray(self._print.data.log_exposure, dtype=np.float64)
        gamma = np.broadcast_to(np.asarray(self._print_render.density_curve_gamma, dtype=np.float64), (3,))
        density = ops.interp_curves(
            ctx,
            ctx.as_image(log_raw),
            log_exposure[:, None] / gamma[None, :],
            self._print.data.density_curves,
        )
        ctx.flush()
        return density


class MetalScanningStage(ScanningStage):

    @timeit("_scan")
    def scan(self, density_channels):
        ctx = get_context()
        density = ctx.as_image(density_channels)
        glare, density_min, density_max, illuminant_xyz = self._scan_setup()
        output_color_space = self._io.output_color_space

        if self._settings.use_scanner_lut:
            lut = self._lut_service.spectral_lut(self.cmy_to_log_xyz, density_min, density_max, memory='scanner')
            log_xyz = ops.apply_lut_3d(ctx, density, lut, density_min, density_max)
        else:
            channel_density, base_density, scan_illuminant, normalization = self._scan_spectral_terms()
            log_xyz = ops.spectral_transmission(
                ctx,
                density,
                channel_density,
                base_density,
                np.asarray(scan_illuminant)[:, None] * np.asarray(STANDARD_OBSERVER_CMFS[:]),
                scale=1.0 / normalization,
            )

        xyz_of_primaries = colour.XYZ_to_RGB(
            np.eye(3),
            colourspace=output_color_space,
            apply_cctf_encoding=False,
            illuminant=colour.XYZ_to_xy(illuminant_xyz),
        )
        rgb = ops.scan_xyz_to_rgb(
            ctx,
            log_xyz,
            np.asarray(xyz_of_primaries).T,
            correction=self._color_reference_service.black_white_xyz_correction_coefficients(),
            glare=self._glare_amount(ctx, glare, density.height, density.width),
            glare_xyz=illuminant_xyz / 100.0,
        )
        rgb = self._apply_blur_and_unsharp_gpu(ctx, rgb)
        result = self._apply_cctf_encoding_and_clip_gpu(ctx, rgb, output_color_space)
        ctx.flush()
        return result

    # private methods

    def _glare_amount(self, ctx, glare, height: int, width: int) -> GpuImage | None:
        """GPU version of spektrafilm.model.glare.compute_random_glare_amount, in percent."""
        if glare is None or not glare.active or not glare.percent > 0:
            return None
        amount = ops.lognormal_noise(
            ctx,
            height,
            width,
            glare.percent,
            glare.roughness * glare.percent,
            channels=1,
            seed=ops.new_seed(),
            stream=2,
        )
        return ops.gaussian_blur(ctx, amount, (glare.blur, 0.0, 0.0))

    def _apply_blur_and_unsharp_gpu(self, ctx, rgb: GpuImage) -> GpuImage:
        if self._scanner.lens_blur > 0:
            rgb = ops.gaussian_blur(ctx, rgb, self._scanner.lens_blur)
        sigma, amount = self._scanner.unsharp_mask
        if sigma > 0 and amount > 0:
            blurred = ops.gaussian_blur(ctx, rgb, sigma)
            rgb = ops.affine_combine(ctx, rgb, blurred, a=1.0 + amount, b=-amount)
        return rgb

    def _apply_cctf_encoding_and_clip_gpu(self, ctx, rgb: GpuImage, output_color_space: str):
        if not self._io.output_cctf_encoding:
            return ops.encode_output(ctx, rgb)
        transfer = _output_transfer(output_color_space)
        if transfer is None:
            # transfer functions without a kernel are encoded by colour, as on the CPU
            return self._apply_cctf_encoding_and_clip(rgb.to_numpy())
        rgb_of_primaries = colour.RGB_to_RGB(
            np.eye(3),
            output_color_space,
            output_color_space,
            apply_cctf_decoding=False,
            apply_cctf_encoding=False,
        )
        return ops.encode_output(ctx, rgb, matrix=np.asarray(rgb_of_primaries).T, transfer=transfer)

