import numpy as np

from goph547lab00.arrays import (
    square_ones,
)


def main():
    # Part A: quick package test
    print("Part A test")
    A_np = np.ones((3, 3))
    A = square_ones(3)
    print(f"A_np:\n{A_np}")
    print(f"A:\n{A}")


    # Part B: NumPy operations
    print("\n Part B: NumPy operations")

    # 1) Create an array of ones with 3 rows and 5 columns
    ones_3x5 = np.ones((3, 5))
    print("\n1) Ones array (3x5):")
    print(ones_3x5)

    # 2) Produce an array of NaN with 6 rows and 3 columns
    nan_6x3 = np.full((6, 3), np.nan)
    print("\n2) NaN array (6x3):")
    print(nan_6x3)

    # 3) Create a column vector of odd numbers between 44 and 75
    odd_vec = np.arange(45, 76, 2).reshape(-1, 1)
    print("\n3) Odd column vector (44–75):")
    print(odd_vec)

    # 4) Find the sum of the vector produced in #3
    odd_sum = np.sum(odd_vec)
    print("\n4) Sum of odd vector:")
    print(odd_sum)

    # 5) Produce the array A
    A = np.array([
        [5, 7, 2],
        [1, -2, 3],
        [4, 4, 4]
    ])
    print("\n5) Array A:")
    print(A)

    # 6) Using a single command, produce the array B
    B = np.eye(3)
    print("\n6) Array B:")
    print(B)

    # 7) Element-wise multiplication of A and B
    elem_mult = A * B
    print("\n7) Element-wise multiplication A ⊙ B:")
    print(elem_mult)

    # 8) Dot product (matrix multiplication) of A and B
    dot_prod = A @ B
    print("\n8) Dot product A @ B:")
    print(dot_prod)

    # 9) Cross product of A and B
    cross_prod = np.cross(A, B)
    print("\n9) Cross product np.cross(A, B):")
    print(cross_prod)


if __name__ == "__main__":
    main()

 
    # Part B: Image tasks (10–16)
    print("\n Part B: Image tasks")

    import matplotlib.pyplot as plt
    from PIL import Image

    img_path = "examples/rock_canyon.jpg"

    # 10) Load image as NumPy array
    img = np.asarray(Image.open(img_path))
    print("\n10) Loaded image array shape (H, W, C):", img.shape)

    # 11) Plot image
    plt.figure()
    plt.imshow(img)
    plt.title("rock_canyon.jpg")
    plt.axis("off")
    plt.show()

    print("11) Shape of array corresponding to image:", img.shape)

    # 12) Re-open image converting to grayscale
    gray = np.asarray(Image.open(img_path).convert("L"))
    print("\n12) Grayscale image array shape (H, W):", gray.shape)

    plt.figure()
    plt.imshow(gray, cmap="gray")
    plt.title("rock_canyon.jpg (grayscale)")
    plt.axis("off")
    plt.show()

    # 13) Create a smaller image array 
    H, W = gray.shape
    y0, y1 = int(0.20 * H), int(0.90 * H)
    x0, x1 = int(0.18 * W), int(0.45 * W)

    small_gray_image = gray[y0:y1, x0:x1]
    print("\n13) small_gray_image shape:", small_gray_image.shape)

    plt.figure()
    plt.imshow(small_gray_image, cmap="gray")
    plt.title("small_gray_image")
    plt.axis("off")
    plt.show()

    # 14–16) Make subplots with two plots
    # i) mean along y-direction plotted vs x-coordinate
    # ii) mean along x-direction plotted vs y-coordinate
    R = img[:, :, 0].astype(float)
    G = img[:, :, 1].astype(float)
    B = img[:, :, 2].astype(float)

    # Means vs x (average down rows => axis=0)
    mean_R_x = R.mean(axis=0)
    mean_G_x = G.mean(axis=0)
    mean_B_x = B.mean(axis=0)
    mean_RGB_x = (mean_R_x + mean_G_x + mean_B_x) / 3.0

    # Means vs y (average across columns => axis=1)
    mean_R_y = R.mean(axis=1)
    mean_G_y = G.mean(axis=1)
    mean_B_y = B.mean(axis=1)
    mean_RGB_y = (mean_R_y + mean_G_y + mean_B_y) / 3.0

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    # (i) x-coordinate on horizontal axis
    x = np.arange(W)
    axs[0].plot(x, mean_R_x, color="red", label="Mean R")
    axs[0].plot(x, mean_G_x, color="green", label="Mean G")
    axs[0].plot(x, mean_B_x, color="blue", label="Mean B")
    axs[0].plot(x, mean_RGB_x, color="black", linewidth=3, label="Mean RGB")
    axs[0].set_title("Mean RGB vs x-coordinate")
    axs[0].set_xlabel("x (pixel index)")
    axs[0].set_ylabel("Mean colour value")
    axs[0].legend()

    # (ii) y-coordinate on vertical axis (plot colour vs y)
    y = np.arange(H)
    axs[1].plot(mean_R_y, y, color="red", label="Mean R")
    axs[1].plot(mean_G_y, y, color="green", label="Mean G")
    axs[1].plot(mean_B_y, y, color="blue", label="Mean B")
    axs[1].plot(mean_RGB_y, y, color="black", linewidth=3, label="Mean RGB")
    axs[1].set_title("Mean RGB vs y-coordinate")
    axs[1].set_xlabel("Mean colour value")
    axs[1].set_ylabel("y (pixel index)")
    axs[1].invert_yaxis()  # so y=0 is at the top like an image
    axs[1].legend()

    out_path = "examples/rock_canyon_RGB_summary.png"
    fig.savefig(out_path, dpi=200)
    print("\n16) Saved RGB summary figure to:", out_path)
    plt.show()
