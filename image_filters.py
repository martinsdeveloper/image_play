import cv2
import numpy as np

def apply_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def apply_blur(image, kernel_size=(5, 5)):
    return cv2.GaussianBlur(image, kernel_size, 0)

def apply_edge_detection(image):
    gray = apply_grayscale(image)
    edges = cv2.Canny(gray, 100, 200)
    return edges

if __name__ == "__main__":
    image = cv2.imread("./input/test_image.jpg")
    if image is None:
        raise FileNotFoundError("Image not found. Make sure 'test_image.jpg' exists.")

    gray = apply_grayscale(image)
    blur = apply_blur(image, (53, 5))
    edges = apply_edge_detection(image)

    cv2.imwrite("output/grayscale.jpg", gray)
    cv2.imwrite("output/blur.jpg", blur)
    cv2.imwrite("output/edges.jpg", edges)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
