import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, mean_squared_error, structural_similarity
from skimage.restoration import richardson_lucy
import time

# =====================================================
# 1. LOAD ORIGINAL
# =====================================================
original_uint8 = cv2.imread('image1.jpeg')

if original_uint8 is None:
    raise FileNotFoundError("image1.jpeg tidak ditemukan!")

original_uint8 = cv2.cvtColor(original_uint8, cv2.COLOR_BGR2RGB)
original = original_uint8.astype(np.float32)

# =====================================================
# 2. ESTIMASI PSF (Motion Blur 30°, Length 15)
# =====================================================
def motion_psf(length=15, angle=30):
    psf = np.zeros((length, length))
    center = length // 2
    angle = np.deg2rad(angle)

    for i in range(length):
        x = int(center + (i - center) * np.cos(angle))
        y = int(center + (i - center) * np.sin(angle))
        if 0 <= x < length and 0 <= y < length:
            psf[y, x] = 1

    psf /= psf.sum()
    return psf

psf = motion_psf(15, 30)

# =====================================================
# 3. APPLY MOTION BLUR
# =====================================================
def apply_blur_color(image, psf):
    result = np.zeros_like(image)
    for c in range(3):
        H = np.fft.fft2(psf, s=image[:,:,c].shape)
        F = np.fft.fft2(image[:,:,c])
        G = H * F
        result[:,:,c] = np.real(np.fft.ifft2(G))
    return result

blurred = apply_blur_color(original, psf)

# =====================================================
# 4. TAMBAH NOISE
# =====================================================
gaussian_noise = np.random.normal(0, 20, original.shape)
blur_gaussian = blurred + gaussian_noise

sp_noise = blurred.copy()
prob = 0.05
rand = np.random.rand(*original.shape[:2])

for c in range(3):
    sp_noise[:,:,c][rand < prob/2] = 0
    sp_noise[:,:,c][rand > 1 - prob/2] = 255

blurred = np.clip(blurred, 0, 255)
blur_gaussian = np.clip(blur_gaussian, 0, 255)
sp_noise = np.clip(sp_noise, 0, 255)

# =====================================================
# 5. INVERSE FILTER
# =====================================================
def inverse_filter_color(img_blur, psf):
    result = np.zeros_like(img_blur)
    eps = 1e-3
    for c in range(3):
        H = np.fft.fft2(psf, s=img_blur[:,:,c].shape)
        G = np.fft.fft2(img_blur[:,:,c])
        F_hat = G / (H + eps)
        result[:,:,c] = np.real(np.fft.ifft2(F_hat))
    return result

# =====================================================
# 6. WIENER FILTER
# =====================================================
def wiener_filter_color(img_blur, psf, reference_blur):
    result = np.zeros_like(img_blur)
    for c in range(3):
        H = np.fft.fft2(psf, s=img_blur[:,:,c].shape)
        G = np.fft.fft2(img_blur[:,:,c])

        noise_var = np.var(img_blur[:,:,c] - reference_blur[:,:,c])
        signal_var = np.var(reference_blur[:,:,c])
        K = noise_var / signal_var if signal_var != 0 else 0.01

        H_conj = np.conj(H)
        F_hat = (H_conj / (np.abs(H)**2 + K)) * G
        result[:,:,c] = np.real(np.fft.ifft2(F_hat))

    return result

# =====================================================
# 7. LUCY-RICHARDSON
# =====================================================
def lucy_color(img_blur, psf):
    result = np.zeros_like(img_blur)
    for c in range(3):
        channel = img_blur[:,:,c] / 255
        lucy = richardson_lucy(channel, psf, num_iter=20)
        result[:,:,c] = lucy * 255
    return result

# =====================================================
# 8. EVALUASI
# =====================================================
def evaluate(original, restored):
    restored = np.clip(restored, 0, 255)
    mse = mean_squared_error(original, restored)
    psnr = peak_signal_noise_ratio(original, restored, data_range=255)
    ssim = structural_similarity(original, restored, channel_axis=2, data_range=255)
    return mse, psnr, ssim

datasets = {
    "Motion Blur": blurred,
    "Gaussian + Blur": blur_gaussian,
    "SP + Blur": sp_noise
}

results_table = []

for name, degraded in datasets.items():

    print(f"\n===== {name} =====")

    start = time.time()
    inv = inverse_filter_color(degraded, psf)
    inv_time = time.time() - start
    mse_i, psnr_i, ssim_i = evaluate(original, inv)

    start = time.time()
    wnr = wiener_filter_color(degraded, psf, blurred)
    wnr_time = time.time() - start
    mse_w, psnr_w, ssim_w = evaluate(original, wnr)

    start = time.time()
    lucy = lucy_color(degraded, psf)
    lucy_time = time.time() - start
    mse_l, psnr_l, ssim_l = evaluate(original, lucy)

    print(f"Inverse  | MSE:{mse_i:.2f} PSNR:{psnr_i:.2f} SSIM:{ssim_i:.4f} Time:{inv_time:.4f}s")
    print(f"Wiener   | MSE:{mse_w:.2f} PSNR:{psnr_w:.2f} SSIM:{ssim_w:.4f} Time:{wnr_time:.4f}s")
    print(f"Lucy-R   | MSE:{mse_l:.2f} PSNR:{psnr_l:.2f} SSIM:{ssim_l:.4f} Time:{lucy_time:.4f}s")

    results_table.append([name, "Inverse", f"{mse_i:.2f}", f"{psnr_i:.2f}", f"{ssim_i:.4f}", f"{inv_time:.4f}"])
    results_table.append([name, "Wiener", f"{mse_w:.2f}", f"{psnr_w:.2f}", f"{ssim_w:.4f}", f"{wnr_time:.4f}"])
    results_table.append([name, "Lucy-R", f"{mse_l:.2f}", f"{psnr_l:.2f}", f"{ssim_l:.4f}", f"{lucy_time:.4f}"])

# =====================================================
# 9. VISUALISASI CITRA + TABEL
# =====================================================
fig = plt.figure(figsize=(16,12))

plt.subplot(3,2,1)
plt.imshow(original_uint8)
plt.title("Original")
plt.axis('off')

plt.subplot(3,2,2)
plt.imshow(blurred.astype(np.uint8))
plt.title("Motion Blur 30°, L=15")
plt.axis('off')

plt.subplot(3,2,3)
plt.imshow(blur_gaussian.astype(np.uint8))
plt.title("Gaussian (σ=20) + Blur")
plt.axis('off')

plt.subplot(3,2,4)
plt.imshow(sp_noise.astype(np.uint8))
plt.title("Salt & Pepper (5%) + Blur")
plt.axis('off')

plt.subplot(3,1,3)
plt.axis('off')

column_labels = ["Degradasi", "Metode", "MSE", "PSNR", "SSIM", "Time (s)"]

table = plt.table(
    cellText=results_table,
    colLabels=column_labels,
    loc='center',
    cellLoc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)

plt.title("Tabel Perbandingan Metrik Restorasi", fontsize=14, pad=20)
plt.tight_layout()
plt.show()

# =====================================================
# 10. VISUALISASI SPEKTRUM FREKUENSI
# =====================================================
def magnitude_spectrum(image):
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(1 + np.abs(fshift))
    return magnitude

spec_original = magnitude_spectrum(original_uint8)
spec_blur = magnitude_spectrum(blurred)
spec_gaussian = magnitude_spectrum(blur_gaussian)
spec_sp = magnitude_spectrum(sp_noise)

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(spec_original, cmap='gray')
plt.title("Spektrum - Original")
plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(spec_blur, cmap='gray')
plt.title("Spektrum - Motion Blur")
plt.axis('off')

plt.subplot(2,2,3)
plt.imshow(spec_gaussian, cmap='gray')
plt.title("Spektrum - Gaussian + Blur")
plt.axis('off')

plt.subplot(2,2,4)
plt.imshow(spec_sp, cmap='gray')
plt.title("Spektrum - SP + Blur")
plt.axis('off')

plt.tight_layout()
plt.show()