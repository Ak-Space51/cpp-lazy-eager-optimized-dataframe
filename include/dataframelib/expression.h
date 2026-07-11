#pragma once
#include <arrow/api.h>
#include <arrow/datum.h>
#include <memory>
#include <string>
#include <variant>
#include <set>
#include <type_traits>

namespace dataframelib {

class Expr;
using LiteralValue = std::variant<int32_t, int64_t, float, double, bool, std::string>;

enum class ExprType { Column, Literal, Alias, BinaryOp, UnaryOp, Aggregation, StringFunc };
enum class BinaryOpType { Add, Sub, Mul, Div, Mod, Eq, Neq, Lt, Lte, Gt, Gte, And, Or };
enum class UnaryOpType  { Abs, Not, IsNull, IsNotNull };
enum class AggType      { Sum, Mean, Count, Min, Max };
enum class StringFuncType { Length, Contains, StartsWith, EndsWith, ToLower, ToUpper };



class ExprPtr {
public:
    std::shared_ptr<Expr> ptr_;

    ExprPtr() = default;
    ExprPtr(std::shared_ptr<Expr> p) : ptr_(std::move(p)) {}

    Expr* operator->() const { return ptr_.get(); }
    Expr* get()        const { return ptr_.get(); }
    explicit operator bool() const { return ptr_ != nullptr; }

    
    ExprPtr alias(const std::string& name) const;
    ExprPtr abs() const;
    ExprPtr is_null() const;
    ExprPtr is_not_null() const;
    ExprPtr sum() const;
    ExprPtr mean() const;
    ExprPtr count() const;
    ExprPtr min() const;
    ExprPtr max() const;
    ExprPtr length() const;
    ExprPtr contains(const std::string& s) const;
    ExprPtr starts_with(const std::string& s) const;
    ExprPtr ends_with(const std::string& s) const;
    ExprPtr to_lower() const;
    ExprPtr to_upper() const;
};

class Expr {
public:
    ExprType type = ExprType::Literal;
    std::string column_name;
    LiteralValue literal_value{int32_t(0)};
    std::string alias_name;
    BinaryOpType binary_op = BinaryOpType::Add;
    UnaryOpType unary_op = UnaryOpType::Abs;
    AggType agg_type = AggType::Sum;
    StringFuncType string_func = StringFuncType::Length;
    std::string string_arg;
    ExprPtr child, left, right;

    arrow::Result<arrow::Datum> evaluate(
        const std::shared_ptr<arrow::RecordBatch>& batch) const;

    std::string output_name() const;
    std::set<std::string> referenced_columns() const;
    bool is_constant() const;
    bool is_aggregation() const { return type == ExprType::Aggregation; }
    ExprPtr clone() const;
    std::string to_string() const;
};


ExprPtr col(const std::string& name);
ExprPtr lit(int32_t v);
ExprPtr lit(int64_t v);
ExprPtr lit(float v);
ExprPtr lit(double v);
ExprPtr lit(bool v);
ExprPtr lit(const std::string& v);
ExprPtr lit(const char* v);

ExprPtr operator+(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator-(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator*(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator/(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator%(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator==(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator!=(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator<(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator<=(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator>(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator>=(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator&(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator|(const ExprPtr& l, const ExprPtr& r);
ExprPtr operator~(const ExprPtr& e);

#define DFLIB_SCALAR_BINOP_(OP) \
    template<typename T, typename = std::enable_if_t< \
        std::is_arithmetic_v<std::decay_t<T>> && !std::is_same_v<std::decay_t<T>, bool>>> \
    inline ExprPtr operator OP(const ExprPtr& l, T r) { return l OP lit(r); } \
    template<typename T, typename = std::enable_if_t< \
        std::is_arithmetic_v<std::decay_t<T>> && !std::is_same_v<std::decay_t<T>, bool>>> \
    inline ExprPtr operator OP(T l, const ExprPtr& r) { return lit(l) OP r; }
DFLIB_SCALAR_BINOP_(+) DFLIB_SCALAR_BINOP_(-) DFLIB_SCALAR_BINOP_(*)
DFLIB_SCALAR_BINOP_(/) DFLIB_SCALAR_BINOP_(%)
#undef DFLIB_SCALAR_BINOP_

#define DFLIB_SCALAR_CMP_(OP) \
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<std::decay_t<T>>>> \
    inline ExprPtr operator OP(const ExprPtr& l, T r) { return l OP lit(r); } \
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<std::decay_t<T>>>> \
    inline ExprPtr operator OP(T l, const ExprPtr& r) { return lit(l) OP r; }
DFLIB_SCALAR_CMP_(==) DFLIB_SCALAR_CMP_(!=) DFLIB_SCALAR_CMP_(<)
DFLIB_SCALAR_CMP_(<=) DFLIB_SCALAR_CMP_(>) DFLIB_SCALAR_CMP_(>=)
#undef DFLIB_SCALAR_CMP_

//literal comparisons
inline ExprPtr operator==(const ExprPtr& l, const char* r) { return l == lit(r); }
inline ExprPtr operator==(const char* l, const ExprPtr& r) { return lit(l) == r; }
inline ExprPtr operator!=(const ExprPtr& l, const char* r) { return l != lit(r); }
inline ExprPtr operator!=(const char* l, const ExprPtr& r) { return lit(l) != r; }

} 