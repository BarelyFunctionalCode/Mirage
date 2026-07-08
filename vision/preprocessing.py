import numpy as np
import cv2

def gkern(l=5, sig=1.):
    ax = np.linspace(-(l - 1) / 2., (l - 1) / 2., l)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sig))
    return (gauss / gauss.sum()).reshape(-1, 1)

def process_color_data(data):
  data = cv2.flip(data, 1)  # Flip horizontally for mirror effect
  return data

def process_depth_data(data, previous_data):
  data = cv2.flip(data, 1)  # Flip horizontally for mirror effect
  data = data.astype(np.uint16)

  # Apply morphological opening to remove small noise
  kern1d = cv2.getGaussianKernel(5, 1)
  kernel5 = np.outer(kern1d, kern1d)
  data = cv2.morphologyEx(data, cv2.MORPH_OPEN, kernel5)

  # Invalidate depth values greater than 2047
  data[data > 2047] = 2047
  
  # Reduce values of depths to intervals of 50mm
  data = (data // 50) * 50

  # Interpolate missing depth values
  iterations = 8
  block_size = 3

  # Mask for invalid pixels only within valid region
  # row 20-470, col 20-600
  # rows, cols = np.ogrid[0:data.shape[0], 0:data.shape[1]]
  invalid_mask = (data == 0) #& (rows >= 20) & (rows < 470) & (cols >= 20) & (cols < 600)

  invalid_pixel_data = np.zeros_like(data, dtype=np.uint8)

  for _ in range(iterations):
    # print(len(data[invalid_mask]), "invalid pixels before interpolation", "block size:", block_size, "iteration:", _)
    invalid_pixel_data[invalid_mask] += 1
    kern1d = cv2.getGaussianKernel(int(block_size), 1)
    kernel = np.outer(kern1d, kern1d)
    downsampled_maxes = cv2.dilate(data, kernel)
    larger_mask = downsampled_maxes > data
    combined_mask = invalid_mask & larger_mask
    data[combined_mask] = downsampled_maxes[combined_mask]
    invalid_mask = (data == 0) #& (rows >= 20) & (rows < 470) & (cols >= 20) & (cols < 600)

    block_size += 2  # Increase block size for next iteration

  data = cv2.dilate(data, cv2.getGaussianKernel(9, 1), iterations=1)

  # Get a copy of the depth data before historical smoothing
  presmoothed_data = data.copy()

  # Combine with previous depth data to reduce noise
  if previous_data is not None:
    difference_threshold = 100  # depth units
    difference_map = np.max(np.abs(data.astype(np.int16) - previous_data.astype(np.int16)) - difference_threshold, 0)

    # Disregard small differences
    data = np.where(difference_map > 0, data, previous_data).astype(np.uint16)

    # Combine current and new depth data weighing larger changes less
    max_depth = np.max(previous_data)
    weight = np.clip((max_depth - difference_map) / max_depth, 0, 0.5)
    data = (weight * data + (1 - weight) * previous_data).astype(np.uint16)

  # Apply a median filter to smooth the depth data
  data = cv2.medianBlur(data, 5)

  # np.savetxt("invalid_pixel_data.txt", invalid_pixel_data, fmt='%d')

  return data, presmoothed_data, invalid_pixel_data