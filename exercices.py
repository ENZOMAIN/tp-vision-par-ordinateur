import cv2
import numpy as np


def dimensions(image):
    return image.shape


def extraire_canaux(image):
    return image[:, :, 0], image[:, :, 1], image[:, :, 2]


def sans_rouge(image):
    copie = image.copy()
    copie[:, :, 0] = 0
    return copie


def vers_gris(image):
    return image.mean(axis=2)


def inverser_couleurs(image):
    return 255 - image


def filtre_flou(image):
    return cv2.filter2D(image, -1, np.ones((3, 3), np.float32) / 9)


def filtre_accentuation(image):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return cv2.filter2D(image, -1, kernel)


def filtre_contours_verticaux(image):
    kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    return np.abs(cv2.filter2D(image, cv2.CV_32F, kernel))


def filtre_contours_horizontaux(image):
    kernel = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)
    return np.abs(cv2.filter2D(image, cv2.CV_32F, kernel))


def filtre_relief(image):
    kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32)
    return cv2.filter2D(image, -1, kernel)


def convolution(image, kernel):
    H, L = image.shape
    Kh, Kl = kernel.shape
    sortie = np.zeros((H - Kh + 1, L - Kl + 1))
    for i in range(sortie.shape[0]):
        for j in range(sortie.shape[1]):
            sortie[i, j] = np.sum(image[i:i + Kh, j:j + Kl] * kernel)
    return sortie


def max_pooling(image, pool_size=2):
    h, l = image.shape[0] // pool_size, image.shape[1] // pool_size
    sortie = np.zeros((h, l), dtype=image.dtype)
    for i in range(h):
        for j in range(l):
            region = image[i * pool_size:(i + 1) * pool_size, j * pool_size:(j + 1) * pool_size]
            sortie[i, j] = region.max()
    return sortie
