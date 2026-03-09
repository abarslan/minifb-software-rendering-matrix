#pragma once
#include <vector>
#include <stdexcept>
#include <cstddef>   // for size_t
#include <iostream>
#include <cmath>
#include <type_traits>

template<typename T>
class Matrix {
public:
    // default constructor
    Matrix();
    // (rows, cols, initialValue) constructor
    Matrix(size_t rows, size_t cols, const T& initialValue = T());
    // copy constructor
    Matrix(const Matrix& other);
    // move constructor
    Matrix(Matrix&& other) noexcept;
    // copy assignment
    Matrix& operator=(const Matrix& other);
    // move assignment
    Matrix& operator=(Matrix&& other) noexcept;

    // element access
    T& operator()(size_t row, size_t col);
    const T& operator()(size_t row, size_t col) const;

    // mathematical operations 
    Matrix operator+(const Matrix& other) const;
    Matrix& operator+=(const Matrix& other);
    Matrix operator-(const Matrix& other) const;
    Matrix& operator-=(const Matrix& other);
    Matrix operator*(const Matrix& other) const;
    Matrix& operator*=(const Matrix& other);
    Matrix operator*(const T& scalar) const;
    Matrix operator/(const T& scalar) const;
    Matrix& operator*=(const T& scalar);
    Matrix& operator/=(const T& scalar);

    Matrix operator+() const;
    Matrix operator-() const;

    Matrix transpose() const;
    static Matrix identity(size_t n);
    Matrix pow(size_t k) const;
    Matrix operator^(size_t k) const;

    // determinant / inverse (square only)
    T det() const;

    T determinant() const { return det(); }
    Matrix inverse() const;

    bool operator==(const Matrix& other) const;
    bool operator!=(const Matrix& other) const;

    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }

private:
    size_t rows_;
    size_t cols_;
    std::vector<T> data_;
};

// declarations for algorithms implemented in MatrixAlgorithms.hpp
namespace linalg {
    template<typename T>
    T determinant(const Matrix<T>& a);

    template<typename T>
    Matrix<T> inverse(const Matrix<T>& a);
}

// constructors and assignment

template<typename T>
Matrix<T>::Matrix() : rows_(0), cols_(0), data_() {}

template<typename T>
Matrix<T>::Matrix(size_t rows, size_t cols, const T& initialValue)
    : rows_(rows), cols_(cols), data_(rows * cols, initialValue) {}

template<typename T>
Matrix<T>::Matrix(const Matrix& other)
    : rows_(other.rows_), cols_(other.cols_), data_(other.data_) {}

template<typename T>
Matrix<T>::Matrix(Matrix&& other) noexcept
    : rows_(other.rows_), cols_(other.cols_), data_(std::move(other.data_)) {
    other.rows_ = 0;
    other.cols_ = 0;
}

template<typename T>
Matrix<T>& Matrix<T>::operator=(const Matrix& other) {
    if (this != &other) {
        rows_ = other.rows_;
        cols_ = other.cols_;
        data_ = other.data_;
    }
    return *this;
}

template<typename T>
Matrix<T>& Matrix<T>::operator=(Matrix&& other) noexcept {
    if (this != &other) {
        rows_ = other.rows_;
        cols_ = other.cols_;
        data_ = std::move(other.data_);
        other.rows_ = 0;
        other.cols_ = 0;
    }
    return *this;
}

//element access

template<typename T>
T& Matrix<T>::operator()(size_t row, size_t col) {
    if (row >= rows_ || col >= cols_)
        throw std::out_of_range("Matrix index out of range");
    return data_[row * cols_ + col];
}

template<typename T>
const T& Matrix<T>::operator()(size_t row, size_t col) const {
    if (row >= rows_ || col >= cols_)
        throw std::out_of_range("Matrix index out of range");
    return data_[row * cols_ + col];
}

// basic mathematical operations

template<typename T>
Matrix<T> Matrix<T>::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix addition, dimensions mismatch");
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i)
        result.data_[i] = data_[i] + other.data_[i];
    return result;
}

template<typename T>
Matrix<T>& Matrix<T>::operator+=(const Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix addition, dimensions mismatch");
    for (size_t i = 0; i < data_.size(); ++i)
        data_[i] += other.data_[i];
    return *this;
}

template<typename T>
Matrix<T> Matrix<T>::operator-(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix subtraction, dimensions mismatch");
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i)
        result.data_[i] = data_[i] - other.data_[i];
    return result;
}

template<typename T>
Matrix<T>& Matrix<T>::operator-=(const Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix subtraction, dimensions mismatch");
    for (size_t i = 0; i < data_.size(); ++i)
        data_[i] -= other.data_[i];
    return *this;
}

template<typename T>
Matrix<T> Matrix<T>::operator*(const Matrix& other) const {
    if (cols_ != other.rows_)
        throw std::invalid_argument("Matrix multiplication, dimensions mismatch");
    Matrix result(rows_, other.cols_, T(0));
    for (size_t i = 0; i < rows_; ++i)
        for (size_t k = 0; k < cols_; ++k)
            for (size_t j = 0; j < other.cols_; ++j)
                result(i, j) += (*this)(i, k) * other(k, j);
    return result;
}

template<typename T>
Matrix<T> Matrix<T>::operator*(const T& scalar) const {
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i)
        result.data_[i] = data_[i] * scalar;
    return result;
}

template<typename T>
Matrix<T> Matrix<T>::operator/(const T& scalar) const {
    if (scalar == T(0))
        throw std::invalid_argument("Matrix division, scalar is zero");
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i)
        result.data_[i] = data_[i] / scalar;
    return result;
}

// compound scalar ops

template<typename T>
Matrix<T>& Matrix<T>::operator*=(const T& scalar) {
    for (size_t i = 0; i < data_.size(); ++i)
        data_[i] *= scalar;
    return *this;
}

template<typename T>
Matrix<T>& Matrix<T>::operator/=(const T& scalar) {
    if (scalar == T(0))
        throw std::invalid_argument("Matrix division, scalar is zero");
    for (size_t i = 0; i < data_.size(); ++i)
        data_[i] /= scalar;
    return *this;
}

// unary ops 

template<typename T>
Matrix<T> Matrix<T>::operator+() const {
    return *this;
}

template<typename T>
Matrix<T> Matrix<T>::operator-() const {
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i)
        result.data_[i] = -data_[i];
    return result;
}

//  transpose / identity / power 

template<typename T>
Matrix<T> Matrix<T>::transpose() const {
    Matrix result(cols_, rows_);
    for (size_t i = 0; i < rows_; ++i)
        for (size_t j = 0; j < cols_; ++j)
            result(j, i) = (*this)(i, j);
    return result;
}

template<typename T>
Matrix<T> Matrix<T>::identity(size_t n) {
    Matrix result(n, n, T(0));
    for (size_t i = 0; i < n; ++i)
        result(i, i) = T(1);
    return result;
}

template<typename T>
Matrix<T> Matrix<T>::pow(size_t k) const {
    if (rows_ != cols_)
        throw std::invalid_argument("Power operation, matrix must be square");

    Matrix base(*this);
    Matrix result = identity(rows_);

    while (k > 0) {
        if (k & 1)
            result = result * base;
        k >>= 1;
        if (k > 0)
            base = base * base;
    }

    return result;
}

template<typename T>
Matrix<T> Matrix<T>::operator^(size_t k) const {
    return pow(k);
}

// det / inverse 

template<typename T>
T Matrix<T>::det() const {
    return linalg::determinant(*this);
}

template<typename T>
Matrix<T> Matrix<T>::inverse() const {
    return linalg::inverse(*this);
}

// equality with epsilon for floating types 

template<typename T>
bool Matrix<T>::operator==(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_)
        return false;
    //defined 2 epsilon, for float and for double/long double
    constexpr double EPS_DOUBLE = 1e-9;
    constexpr float EPS_FLOAT = 1e-5f;

    if constexpr (std::is_floating_point_v<T>) {
        if constexpr (std::is_same_v<T, float>) {
            for (size_t i = 0; i < data_.size(); ++i) {
                if (std::abs(data_[i] - other.data_[i]) > EPS_FLOAT)
                    return false;
            }
        } else {
            for (size_t i = 0; i < data_.size(); ++i) {
                if (std::abs(static_cast<double>(data_[i] - other.data_[i])) > EPS_DOUBLE)
                    return false;
            }
        }
    } else {
        for (size_t i = 0; i < data_.size(); ++i) {
            if (data_[i] != other.data_[i])
                return false;
        }
    }
    return true;
}

template<typename T>
bool Matrix<T>::operator!=(const Matrix& other) const {
    return !(*this == other);
}

// scalar * matrix
template<typename T>
Matrix<T> operator*(const T& scalar, const Matrix<T>& matrix) {
    return matrix * scalar;
}

// stream output
template<typename T>
std::ostream& operator<<(std::ostream& os, const Matrix<T>& m) {
    for (size_t i = 0; i < m.rows(); ++i) {
        for (size_t j = 0; j < m.cols(); ++j) {
            if (j > 0) os << ' ';
            os << m(i, j);
        }
        if (i + 1 < m.rows())
            os << '\n';
    }
    return os;
}