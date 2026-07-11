#include "dataframelib/expression.h"
#include <cmath>
#include <algorithm>

namespace dataframelib {

static void chk(const arrow::Status& s) {
    if (!s.ok()) throw std::runtime_error(s.ToString());
}

static double rn(const std::shared_ptr<arrow::Array>& a, int64_t i) {
    switch (a->type_id()) {
        case arrow::Type::INT32:  return static_cast<const arrow::Int32Array&>(*a).Value(i);
        case arrow::Type::INT64:  return static_cast<const arrow::Int64Array&>(*a).Value(i);
        case arrow::Type::FLOAT:  return static_cast<const arrow::FloatArray&>(*a).Value(i);
        case arrow::Type::DOUBLE: return static_cast<const arrow::DoubleArray&>(*a).Value(i);
        default: throw std::runtime_error("not numeric");
    }
}

static bool is_num(const std::shared_ptr<arrow::DataType>& t) {
    auto id = t->id();
    return id == arrow::Type::INT32 || id == arrow::Type::INT64 ||
           id == arrow::Type::FLOAT || id == arrow::Type::DOUBLE;
}

static std::shared_ptr<arrow::DataType> promote(
        const std::shared_ptr<arrow::DataType>& a,
        const std::shared_ptr<arrow::DataType>& b) {
    auto r = [](arrow::Type::type id) {
        switch (id) {
            case arrow::Type::INT32:  return 0; case arrow::Type::INT64: return 1;
            case arrow::Type::FLOAT:  return 2; case arrow::Type::DOUBLE: return 3;
            default: return -1;
        }
    };
    int ra = r(a->id()), rb = r(b->id());
    if (ra < 0 || rb < 0) throw std::runtime_error("cannot promote");
    if ((ra == 1 && rb == 2) || (ra == 2 && rb == 1)) return arrow::float64();
    switch (std::max(ra, rb)) {
        case 0: return arrow::int32();  case 1: return arrow::int64();
        case 2: return arrow::float32(); default: return arrow::float64();
    }
}

static std::shared_ptr<arrow::Array> bcast(
        const std::shared_ptr<arrow::Scalar>& sc, int64_t n) {
    return arrow::MakeArrayFromScalar(*sc, n).ValueOrDie();
}

static std::shared_ptr<arrow::Scalar> lit2sc(const LiteralValue& v) {
    return std::visit([](auto&& x) -> std::shared_ptr<arrow::Scalar> {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T,int32_t>)     return std::make_shared<arrow::Int32Scalar>(x);
        else if constexpr (std::is_same_v<T,int64_t>) return std::make_shared<arrow::Int64Scalar>(x);
        else if constexpr (std::is_same_v<T,float>)   return std::make_shared<arrow::FloatScalar>(x);
        else if constexpr (std::is_same_v<T,double>)  return std::make_shared<arrow::DoubleScalar>(x);
        else if constexpr (std::is_same_v<T,bool>)    return std::make_shared<arrow::BooleanScalar>(x);
        else return std::make_shared<arrow::StringScalar>(x);
    }, v);
}

template<typename B>
static std::shared_ptr<arrow::Array> from_dbl(
        const std::vector<double>& v, const std::vector<uint8_t>& ok, int64_t n) {
    using C = typename B::value_type;
    B b; chk(b.Reserve(n));
    for (int64_t i = 0; i < n; i++) {
        if (ok[i]) chk(b.Append(static_cast<C>(v[i])));
        else       chk(b.AppendNull());
    }
    return b.Finish().ValueOrDie();
}

static std::shared_ptr<arrow::Array> build_num(
        const std::shared_ptr<arrow::DataType>& t,
        const std::vector<double>& v, const std::vector<uint8_t>& ok, int64_t n) {
    switch (t->id()) {
        case arrow::Type::INT32:  return from_dbl<arrow::Int32Builder>(v, ok, n);
        case arrow::Type::INT64:  return from_dbl<arrow::Int64Builder>(v, ok, n);
        case arrow::Type::FLOAT:  return from_dbl<arrow::FloatBuilder>(v, ok, n);
        default:                  return from_dbl<arrow::DoubleBuilder>(v, ok, n);
    }
}

static std::shared_ptr<arrow::Array> do_arith(
        const std::shared_ptr<arrow::Array>& la,
        const std::shared_ptr<arrow::Array>& ra, BinaryOpType op) {
    if (!is_num(la->type()) || !is_num(ra->type()))
        throw std::runtime_error("arithmetic requires numeric columns");
    int64_t n = la->length();
    auto pt = promote(la->type(), ra->type());
    std::vector<double> v(n); std::vector<uint8_t> ok(n);
    for (int64_t i = 0; i < n; i++) {
        if (la->IsNull(i) || ra->IsNull(i)) { ok[i] = 0; continue; }
        double l = rn(la, i), r = rn(ra, i); ok[i] = 1;
        switch (op) {
            case BinaryOpType::Add: v[i] = l + r; break;
            case BinaryOpType::Sub: v[i] = l - r; break;
            case BinaryOpType::Mul: v[i] = l * r; break;
            case BinaryOpType::Div: case BinaryOpType::Mod:
                if (r == 0) { ok[i] = 0; break; }
                v[i] = (op == BinaryOpType::Div) ? l / r : std::fmod(l, r); break;
            default: throw std::runtime_error("bad arith");
        }
    }
    return build_num(pt, v, ok, n);
}

static std::shared_ptr<arrow::Array> do_cmp(
        const std::shared_ptr<arrow::Array>& la,
        const std::shared_ptr<arrow::Array>& ra, BinaryOpType op) {
    int64_t n = la->length();
    bool is_str = la->type_id() == arrow::Type::STRING;
    arrow::BooleanBuilder b; chk(b.Reserve(n));
    for (int64_t i = 0; i < n; i++) {
        if (la->IsNull(i) || ra->IsNull(i)) { chk(b.AppendNull()); continue; }
        int c;
        if (is_str) {
            c = static_cast<const arrow::StringArray&>(*la).GetView(i).compare(
                static_cast<const arrow::StringArray&>(*ra).GetView(i));
        } else {
            double l = rn(la, i), r = rn(ra, i);
            c = (l < r) ? -1 : (l > r) ? 1 : 0;
        }
        bool res;
        switch (op) {
            case BinaryOpType::Eq:  res = c == 0; break; case BinaryOpType::Neq: res = c != 0; break;
            case BinaryOpType::Lt:  res = c <  0; break; case BinaryOpType::Lte: res = c <= 0; break;
            case BinaryOpType::Gt:  res = c >  0; break; case BinaryOpType::Gte: res = c >= 0; break;
            default: throw std::runtime_error("bad cmp");
        }
        chk(b.Append(res));
    }
    return b.Finish().ValueOrDie();
}

static std::shared_ptr<arrow::Array> do_bool(
        const std::shared_ptr<arrow::Array>& la,
        const std::shared_ptr<arrow::Array>& ra, BinaryOpType op) {
    int64_t n = la->length();
    auto& bl = static_cast<const arrow::BooleanArray&>(*la);
    auto& br = static_cast<const arrow::BooleanArray&>(*ra);
    arrow::BooleanBuilder b; chk(b.Reserve(n));
    for (int64_t i = 0; i < n; i++) {
        if (la->IsNull(i) || ra->IsNull(i)) chk(b.AppendNull());
        else chk(b.Append(op == BinaryOpType::And
                          ? bl.Value(i) && br.Value(i)
                          : bl.Value(i) || br.Value(i)));
    }
    return b.Finish().ValueOrDie();
}

static std::shared_ptr<arrow::Array> do_unary(
        const std::shared_ptr<arrow::Array>& a, UnaryOpType op) {
    int64_t n = a->length();
    if (op == UnaryOpType::IsNull || op == UnaryOpType::IsNotNull) {
        arrow::BooleanBuilder b; chk(b.Reserve(n));
        for (int64_t i = 0; i < n; i++)
            chk(b.Append(op == UnaryOpType::IsNull ? a->IsNull(i) : a->IsValid(i)));
        return b.Finish().ValueOrDie();
    }
    if (op == UnaryOpType::Not) {
        auto& ba = static_cast<const arrow::BooleanArray&>(*a);
        arrow::BooleanBuilder b; chk(b.Reserve(n));
        for (int64_t i = 0; i < n; i++)
            a->IsNull(i) ? chk(b.AppendNull()) : chk(b.Append(!ba.Value(i)));
        return b.Finish().ValueOrDie();
    }
    std::vector<double> v(n); std::vector<uint8_t> ok(n);
    for (int64_t i = 0; i < n; i++) {
        if (a->IsNull(i)) { ok[i] = 0; continue; }
        v[i] = std::abs(rn(a, i)); ok[i] = 1;
    }
    return build_num(a->type(), v, ok, n);
}

static std::shared_ptr<arrow::Array> do_str(
        const std::shared_ptr<arrow::Array>& a,
        StringFuncType fn, const std::string& arg) {
    int64_t n = a->length();
    auto& sa = static_cast<const arrow::StringArray&>(*a);
    if (fn == StringFuncType::Length) {
        arrow::Int32Builder b; chk(b.Reserve(n));
        for (int64_t i = 0; i < n; i++)
            a->IsNull(i) ? chk(b.AppendNull())
                         : chk(b.Append(static_cast<int32_t>(sa.GetView(i).size())));
        return b.Finish().ValueOrDie();
    }
    if (fn == StringFuncType::Contains || fn == StringFuncType::StartsWith ||
        fn == StringFuncType::EndsWith) {
        arrow::BooleanBuilder b; chk(b.Reserve(n));
        for (int64_t i = 0; i < n; i++) {
            if (a->IsNull(i)) { chk(b.AppendNull()); continue; }
            auto s = sa.GetString(i);
            bool r = fn == StringFuncType::Contains
                ? s.find(arg) != std::string::npos
                : fn == StringFuncType::StartsWith
                    ? (s.size() >= arg.size() && s.compare(0, arg.size(), arg) == 0)
                    : (s.size() >= arg.size() && s.compare(s.size() - arg.size(), arg.size(), arg) == 0);
            chk(b.Append(r));
        }
        return b.Finish().ValueOrDie();
    }
    arrow::StringBuilder b;
    for (int64_t i = 0; i < n; i++) {
        if (a->IsNull(i)) { chk(b.AppendNull()); continue; }
        auto s = sa.GetString(i);
        std::transform(s.begin(), s.end(), s.begin(),
                       fn == StringFuncType::ToLower ? ::tolower : ::toupper);
        chk(b.Append(s));
    }
    return b.Finish().ValueOrDie();
}

static arrow::Datum do_agg(const std::shared_ptr<arrow::Array>& a,
                           AggType agg, int64_t nrows) {
    int64_t n = a->length();
    if (agg == AggType::Count) {
        int64_t c = 0;
        for (int64_t i = 0; i < n; i++) if (a->IsValid(i)) c++;
        return arrow::Datum(bcast(std::make_shared<arrow::Int64Scalar>(c), nrows));
    }
    if (!is_num(a->type())) throw std::runtime_error("agg needs numeric");
    double res = 0; int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a->IsNull(i)) continue;
        double v = rn(a, i);
        if (!cnt) res = (agg == AggType::Sum || agg == AggType::Mean) ? 0 : v;
        if (agg == AggType::Sum || agg == AggType::Mean) res += v;
        else if (agg == AggType::Min) res = cnt ? std::min(res, v) : v;
        else res = cnt ? std::max(res, v) : v;
        cnt++;
    }
    if (agg == AggType::Mean) {
        auto sc = std::make_shared<arrow::DoubleScalar>(cnt ? res / cnt : 0.0);
        if (!cnt) sc->is_valid = false;
        return arrow::Datum(bcast(sc, nrows));
    }
    std::shared_ptr<arrow::Scalar> sc;
    if (!cnt) { sc = arrow::MakeNullScalar(a->type()); }
    else switch (a->type_id()) {
        case arrow::Type::INT32:  sc = std::make_shared<arrow::Int32Scalar>((int32_t)res); break;
        case arrow::Type::INT64:  sc = std::make_shared<arrow::Int64Scalar>((int64_t)res); break;
        case arrow::Type::FLOAT:  sc = std::make_shared<arrow::FloatScalar>((float)res);   break;
        default:                  sc = std::make_shared<arrow::DoubleScalar>(res);          break;
    }
    return arrow::Datum(bcast(sc, nrows));
}

//eval
arrow::Result<arrow::Datum> Expr::evaluate(
        const std::shared_ptr<arrow::RecordBatch>& batch) const {
    switch (type) {
    case ExprType::Column: {
        auto c = batch->GetColumnByName(column_name);
        if (!c) return arrow::Status::Invalid("column not found: " + column_name);
        return arrow::Datum(c);
    }
    case ExprType::Literal:
        return arrow::Datum(bcast(lit2sc(literal_value), batch->num_rows()));
    case ExprType::Alias:
        return child->evaluate(batch);
    case ExprType::BinaryOp: {
        auto la = left->evaluate(batch).ValueOrDie().make_array();
        auto ra = right->evaluate(batch).ValueOrDie().make_array();
        switch (binary_op) {
        case BinaryOpType::Add: case BinaryOpType::Sub: case BinaryOpType::Mul:
        case BinaryOpType::Div: case BinaryOpType::Mod:
            return arrow::Datum(do_arith(la, ra, binary_op));
        case BinaryOpType::Eq:  case BinaryOpType::Neq: case BinaryOpType::Lt:
        case BinaryOpType::Lte: case BinaryOpType::Gt:  case BinaryOpType::Gte:
            return arrow::Datum(do_cmp(la, ra, binary_op));
        case BinaryOpType::And: case BinaryOpType::Or:
            return arrow::Datum(do_bool(la, ra, binary_op));
        }
        break;
    }
    case ExprType::UnaryOp:
        return arrow::Datum(do_unary(child->evaluate(batch).ValueOrDie().make_array(), unary_op));
    case ExprType::StringFunc:
        return arrow::Datum(do_str(child->evaluate(batch).ValueOrDie().make_array(), string_func, string_arg));
    case ExprType::Aggregation:
        return do_agg(child->evaluate(batch).ValueOrDie().make_array(), agg_type, batch->num_rows());
    }
    return arrow::Status::Invalid("unknown expr");
}

// internalbuilders
static ExprPtr mb(const ExprPtr& l, const ExprPtr& r, BinaryOpType op) {
    auto e = std::make_shared<Expr>(); e->type = ExprType::BinaryOp;
    e->binary_op = op; e->left = l; e->right = r; return e;
}
static ExprPtr mu(const ExprPtr& c, UnaryOpType op) {
    auto e = std::make_shared<Expr>(); e->type = ExprType::UnaryOp;
    e->unary_op = op; e->child = c; return e;
}
static ExprPtr ma(const ExprPtr& c, AggType t) {
    auto e = std::make_shared<Expr>(); e->type = ExprType::Aggregation;
    e->agg_type = t; e->child = c; return e;
}
static ExprPtr ms(const ExprPtr& c, StringFuncType t, const std::string& a = "") {
    auto e = std::make_shared<Expr>(); e->type = ExprType::StringFunc;
    e->string_func = t; e->string_arg = a; e->child = c; return e;
}


ExprPtr col(const std::string& n) {
    auto e = std::make_shared<Expr>(); e->type = ExprType::Column;
    e->column_name = n; return e;
}
template<typename T> static ExprPtr lit_impl(T v) {
    auto e = std::make_shared<Expr>(); e->type = ExprType::Literal;
    e->literal_value = v; return e;
}
ExprPtr lit(int32_t v)           { return lit_impl(v); }
ExprPtr lit(int64_t v)           { return lit_impl(v); }
ExprPtr lit(float v)             { return lit_impl(v); }
ExprPtr lit(double v)            { return lit_impl(v); }
ExprPtr lit(bool v)              { return lit_impl(v); }
ExprPtr lit(const std::string& v){ return lit_impl(v); }
ExprPtr lit(const char* v)       { return lit_impl(std::string(v)); }


ExprPtr ExprPtr::alias(const std::string& n) const {
    auto e = std::make_shared<Expr>(); e->type = ExprType::Alias;
    e->alias_name = n; e->child = *this; return e;
}

#define U(name, op) ExprPtr ExprPtr::name() const { return mu(*this, UnaryOpType::op); }
U(abs, Abs) U(is_null, IsNull) U(is_not_null, IsNotNull)
#undef U
#define A(name, op) ExprPtr ExprPtr::name() const { return ma(*this, AggType::op); }
A(sum, Sum) A(mean, Mean) A(count, Count) A(min, Min) A(max, Max)
#undef A
ExprPtr ExprPtr::length()    const { return ms(*this, StringFuncType::Length); }
ExprPtr ExprPtr::to_lower()  const { return ms(*this, StringFuncType::ToLower); }
ExprPtr ExprPtr::to_upper()  const { return ms(*this, StringFuncType::ToUpper); }
ExprPtr ExprPtr::contains(const std::string& s)    const { return ms(*this, StringFuncType::Contains, s); }
ExprPtr ExprPtr::starts_with(const std::string& s) const { return ms(*this, StringFuncType::StartsWith, s); }
ExprPtr ExprPtr::ends_with(const std::string& s)   const { return ms(*this, StringFuncType::EndsWith, s); }

//ops
#define B(op, t) ExprPtr operator op(const ExprPtr& l, const ExprPtr& r) { return mb(l, r, BinaryOpType::t); }
B(+,Add) B(-,Sub) B(*,Mul) B(/,Div) B(%,Mod)
B(==,Eq) B(!=,Neq) B(<,Lt) B(<=,Lte) B(>,Gt) B(>=,Gte) B(&,And) B(|,Or)
#undef B
ExprPtr operator~(const ExprPtr& e) { return mu(e, UnaryOpType::Not); }


std::string Expr::output_name() const {
    if (type == ExprType::Alias) return alias_name;
    if (type == ExprType::Column) return column_name;
    if (child) return child->output_name();
    return "expr";
}

std::set<std::string> Expr::referenced_columns() const {
    std::set<std::string> s;
    if (type == ExprType::Column) s.insert(column_name);
    auto merge = [&](const ExprPtr& e) {
        if (!e) return;
        auto c = e->referenced_columns(); s.insert(c.begin(), c.end());
    };
    merge(left); merge(right); merge(child);
    return s;
}

bool Expr::is_constant() const {
    if (type == ExprType::Literal) return true;
    if (type == ExprType::Column) return false;
    return (!left  || left->is_constant()) &&
           (!right || right->is_constant()) &&
           (!child || child->is_constant());
}

ExprPtr Expr::clone() const {
    auto e = std::make_shared<Expr>(*this);
    if (e->left)  e->left  = ExprPtr(e->left->clone());
    if (e->right) e->right = ExprPtr(e->right->clone());
    if (e->child) e->child = ExprPtr(e->child->clone());
    return e;
}

std::string Expr::to_string() const {
    switch (type) {
        case ExprType::Column:      return "col(" + column_name + ")";
        case ExprType::Literal:     return "lit(...)";
        case ExprType::Alias:       return child->to_string() + ".alias(" + alias_name + ")";
        case ExprType::BinaryOp:    return "(" + left->to_string() + " op " + right->to_string() + ")";
        case ExprType::UnaryOp:     return "unary(" + child->to_string() + ")";
        case ExprType::Aggregation: return "agg(" + child->to_string() + ")";
        case ExprType::StringFunc:  return "strfn(" + child->to_string() + ")";
    }
    return "?";
}

} 