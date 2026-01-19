import numpy as np

from goph547lab00.arrays import (
    square_ones,
)


def main():
    # -------------------------
    # Part A: quick package test
    # -------------------------
    print("=== Part A test ===")
    A_np = np.ones((3, 3))
    A = square_ones(3)
    print(f"A_np:\n{A_np}")
    print(f"A:\n{A}")

    # -------------------------
    # Part B: NumPy operations
    # -------------------------
    print("\n=== Part B: NumPy operations ===")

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
