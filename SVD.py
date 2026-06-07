import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imsave, imread

# Load an image from your directory
image_path = 'C:/Users/vougi/OneDrive/Υπολογιστής/NLA/windows_xp_bliss-wide.jpg'   # Replace with the actual file path (works with jpg and png)
image = imread(image_path, format='jpeg')  # Load the image and convert into a matrix

G = np.mean(image, axis=-1)  # Take the mean along the color channels to convert to grayscale

# Perform SVD decomposition
U, S, VT = np.linalg.svd(G)

# Choose the number of singular values to keep
k = 50

# Reconstruct the matrix using k singular values
G_reconstructed = np.dot(U[:, :k], np.dot(np.diag(S[:k]), VT[:k, :]))

# Plot the original and reconstructed images side by side
plt.figure(figsize=(20, 5))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(G, cmap='gray', interpolation='nearest')
plt.title('Original Image')
plt.colorbar()

# Reconstructed image
plt.subplot(1, 2, 2)
plt.imshow(G_reconstructed, cmap='gray', interpolation='nearest')
plt.title(f'Reconstructed Image (k={k})')
plt.colorbar()

imsave('reconstructed_image.jpg', G_reconstructed, cmap='gray')  # Save the reconstructed image to compare sizes
plt.show()
