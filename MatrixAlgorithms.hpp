#pragma once
#include <stdexcept>
#include <cmath>
#include <algorithm>

template<typename T>
class Matrix;

namespace linalg {

    template<typename T>
    T determinant(const Matrix<T>& inputMatrix) {
        if (inputMatrix.rows() != inputMatrix.cols())
            throw std::invalid_argument("Determinant: matrix must be square");

        const size_t dimension = inputMatrix.rows();
        if (dimension == 0)
            return T(1);
        if (dimension == 1)
            return inputMatrix(0, 0);

        Matrix<T> workingCopy(inputMatrix);
        T result = T(1);
        int swapSign = 1;

        for (size_t pivotCol = 0; pivotCol < dimension; ++pivotCol) {
            // partial pivoting, finds row with largest absolute value in that column
            size_t pivotRow = pivotCol;
            double maxAbsolute = std::abs(static_cast<double>(workingCopy(pivotCol, pivotCol)));
            for (size_t rowIdx = pivotCol + 1; rowIdx < dimension; ++rowIdx) {
                double candidateAbs = std::abs(static_cast<double>(workingCopy(rowIdx, pivotCol)));
                if (candidateAbs > maxAbsolute) {
                    maxAbsolute = candidateAbs;
                    pivotRow = rowIdx;
                }
            }

            if (maxAbsolute == 0.0)
                return T(0);

            if (pivotRow != pivotCol) {
                for (size_t colIdx = 0; colIdx < dimension; ++colIdx)
                    std::swap(workingCopy(pivotCol, colIdx), workingCopy(pivotRow, colIdx));
                swapSign = -swapSign;
            }

            T pivotElement = workingCopy(pivotCol, pivotCol);
            result *= pivotElement;

            for (size_t rowIdx = pivotCol + 1; rowIdx < dimension; ++rowIdx) {
                T scaleFactor = workingCopy(rowIdx, pivotCol) / pivotElement;
                for (size_t colIdx = pivotCol; colIdx < dimension; ++colIdx)
                    workingCopy(rowIdx, colIdx) -= scaleFactor * workingCopy(pivotCol, colIdx);
            }
        }

        if (swapSign == -1)
            result = T(0) - result;

        return result;
    }

    template<typename T>
    Matrix<T> inverse(const Matrix<T>& inputMatrix) {
        if (inputMatrix.rows() != inputMatrix.cols())
            throw std::invalid_argument("Inverse, matrix must be square");

        const size_t dimension = inputMatrix.rows();
        if (dimension == 0)
            throw std::invalid_argument("Inverse, 0x0 matrix");

        Matrix<T> sourceBlock(inputMatrix);
        Matrix<T> inverseBlock(dimension, dimension, T(0));
        for (size_t diagIdx = 0; diagIdx < dimension; ++diagIdx)
            inverseBlock(diagIdx, diagIdx) = T(1);

        for (size_t pivotCol = 0; pivotCol < dimension; ++pivotCol) {
            // partial pivoting
            size_t pivotRow = pivotCol;
            double maxAbsolute = std::abs(static_cast<double>(sourceBlock(pivotCol, pivotCol)));
            for (size_t rowIdx = pivotCol + 1; rowIdx < dimension; ++rowIdx) {
                double candidateAbs = std::abs(static_cast<double>(sourceBlock(rowIdx, pivotCol)));
                if (candidateAbs > maxAbsolute) {
                    maxAbsolute = candidateAbs;
                    pivotRow = rowIdx;
                }
            }

            if (maxAbsolute == 0.0)
                throw std::runtime_error("Inverse, singular matrix");

            if (pivotRow != pivotCol) {
                for (size_t colIdx = 0; colIdx < dimension; ++colIdx) {
                    std::swap(sourceBlock(pivotCol, colIdx), sourceBlock(pivotRow, colIdx));
                    std::swap(inverseBlock(pivotCol, colIdx), inverseBlock(pivotRow, colIdx));
                }
            }

            T pivotElement = sourceBlock(pivotCol, pivotCol);
            for (size_t colIdx = 0; colIdx < dimension; ++colIdx) {
                sourceBlock(pivotCol, colIdx) /= pivotElement;
                inverseBlock(pivotCol, colIdx) /= pivotElement;
            }

            for (size_t rowIdx = 0; rowIdx < dimension; ++rowIdx) {
                if (rowIdx == pivotCol) continue;
                T scaleFactor = sourceBlock(rowIdx, pivotCol);
                for (size_t colIdx = 0; colIdx < dimension; ++colIdx) {
                    sourceBlock(rowIdx, colIdx) -= scaleFactor * sourceBlock(pivotCol, colIdx);
                    inverseBlock(rowIdx, colIdx) -= scaleFactor * inverseBlock(pivotCol, colIdx);
                }
            }
        }

        return inverseBlock;
    }
}

