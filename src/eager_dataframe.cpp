#include "../include/dataframelib/eager_dataframe.h"
#include <arrow/io/file.h>
#include <arrow/csv/api.h>
#include <parquet/arrow/writer.h>
#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace dataframelib {

static void chk(const arrow::Status& s) {
    if (!s.ok()) throw std::runtime_error(s.ToString());
}

static std::shared_ptr<arrow::Array> take_arr(
        const std::shared_ptr<arrow::Array>& src,
        const std::vector<int64_t>& idx) {
    std::unique_ptr<arrow::ArrayBuilder> b;
    chk(arrow::MakeBuilder(arrow::default_memory_pool(), src->type(), &b));
    for (auto i : idx) {
        if (i < 0 || i >= src->length() || src->IsNull(i)) chk(b->AppendNull());
        else chk(b->AppendScalar(*src->GetScalar(i).ValueOrDie()));
    }
    return b->Finish().ValueOrDie();
}

static std::shared_ptr<arrow::Table> take_rows(
        const std::shared_ptr<arrow::Table>& tbl,
        const std::vector<int64_t>& idx) {
    auto ct = tbl->CombineChunks().ValueOrDie();
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols;
    for (int c = 0; c < ct->num_columns(); c++)
        cols.push_back(std::make_shared<arrow::ChunkedArray>(
            take_arr(ct->column(c)->chunk(0), idx)));
    return arrow::Table::Make(ct->schema(), cols);
}

static std::shared_ptr<arrow::RecordBatch> to_batch(
        const std::shared_ptr<arrow::Table>& t) {
    auto ct = t->CombineChunks().ValueOrDie();
    std::vector<std::shared_ptr<arrow::Array>> arrs;
    for (int i = 0; i < ct->num_columns(); i++)
        arrs.push_back(ct->column(i)->chunk(0));
    return arrow::RecordBatch::Make(ct->schema(), ct->num_rows(), arrs);
}

static std::string skey(const std::shared_ptr<arrow::Array>& a, int64_t i) {
    if (a->IsNull(i)) return "\x00NULL";
    return a->GetScalar(i).ValueOrDie()->ToString();
}

static int cmp_scalar(const std::shared_ptr<arrow::Scalar>& a,
                      const std::shared_ptr<arrow::Scalar>& b) {
    if (!a->is_valid && !b->is_valid) return 0;
    if (!a->is_valid) return -1;
    if (!b->is_valid) return 1;
    if (a->type->id() == arrow::Type::STRING) {
        auto va = std::static_pointer_cast<arrow::StringScalar>(a)->value->ToString();
        auto vb = std::static_pointer_cast<arrow::StringScalar>(b)->value->ToString();
        return va.compare(vb);
    }
    auto to_d = [](const std::shared_ptr<arrow::Scalar>& s) {
        switch (s->type->id()) {
            case arrow::Type::INT32:  return (double)std::static_pointer_cast<arrow::Int32Scalar>(s)->value;
            case arrow::Type::INT64:  return (double)std::static_pointer_cast<arrow::Int64Scalar>(s)->value;
            case arrow::Type::FLOAT:  return (double)std::static_pointer_cast<arrow::FloatScalar>(s)->value;
            case arrow::Type::DOUBLE: return std::static_pointer_cast<arrow::DoubleScalar>(s)->value;
            case arrow::Type::BOOL:   return std::static_pointer_cast<arrow::BooleanScalar>(s)->value ? 1.0 : 0.0;
            default: return 0.0;
        }
    };
    double da = to_d(a), db = to_d(b);
    return (da < db) ? -1 : (da > db) ? 1 : 0;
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

static std::shared_ptr<arrow::Scalar> agg_group(
        const std::shared_ptr<arrow::Array>& arr,
        const std::vector<int64_t>& idx, AggType agg) {
    if (agg == AggType::Count) {
        int64_t c = 0;
        for (auto i : idx) if (arr->IsValid(i)) c++;
        return std::make_shared<arrow::Int64Scalar>(c);
    }
    double res = 0; int64_t cnt = 0;
    for (auto i : idx) {
        if (arr->IsNull(i)) continue;
        double v = rn(arr, i);
        if (!cnt) res = (agg == AggType::Sum || agg == AggType::Mean) ? 0 : v;
        if (agg == AggType::Sum || agg == AggType::Mean) res += v;
        else if (agg == AggType::Min) res = cnt ? std::min(res, v) : v;
        else res = cnt ? std::max(res, v) : v;
        cnt++;
    }
    if (agg == AggType::Mean) {
        auto s = std::make_shared<arrow::DoubleScalar>(cnt ? res / cnt : 0);
        if (!cnt) s->is_valid = false; return s;
    }
    if (!cnt) return arrow::MakeNullScalar(arr->type());
    switch (arr->type_id()) {
        case arrow::Type::INT32:  return std::make_shared<arrow::Int32Scalar>((int32_t)res);
        case arrow::Type::INT64:  return std::make_shared<arrow::Int64Scalar>((int64_t)res);
        case arrow::Type::FLOAT:  return std::make_shared<arrow::FloatScalar>((float)res);
        default:                  return std::make_shared<arrow::DoubleScalar>(res);
    }
}


EagerDataFrame::EagerDataFrame(std::shared_ptr<arrow::Table> t) : table_(std::move(t)) {}

EagerDataFrame EagerDataFrame::from_columns(
        const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;
    for (auto& [n, a] : cols) {
        fields.push_back(arrow::field(n, a->type()));
        arrays.push_back(std::make_shared<arrow::ChunkedArray>(a));
    }
    return EagerDataFrame(arrow::Table::Make(arrow::schema(fields), arrays));
}

std::shared_ptr<arrow::ChunkedArray> EagerDataFrame::eval_expr(const ExprPtr& expr) const {
    auto batch = to_batch(table_);
    auto datum = expr->evaluate(batch).ValueOrDie();
    auto arr = datum.make_array();
    return std::make_shared<arrow::ChunkedArray>(arr);
}

void EagerDataFrame::write_csv(const std::string& path) const {
    auto out = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    chk(arrow::csv::WriteCSV(*table_, arrow::csv::WriteOptions::Defaults(), out.get()));
}

void EagerDataFrame::write_parquet(const std::string& path) const {
    auto out = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    chk(parquet::arrow::WriteTable(*table_, arrow::default_memory_pool(), out, 64 * 1024));
}

EagerDataFrame EagerDataFrame::select(const std::vector<std::string>& columns) const {
    std::vector<int> idx;
    for (auto& n : columns) {
        int i = table_->schema()->GetFieldIndex(n);
        if (i < 0) throw std::runtime_error("column not found: " + n);
        idx.push_back(i);
    }
    return EagerDataFrame(table_->SelectColumns(idx).ValueOrDie());
}

EagerDataFrame EagerDataFrame::filter(const ExprPtr& pred) const {
    auto arr = eval_expr(pred)->chunk(0);
    auto& ba = static_cast<const arrow::BooleanArray&>(*arr);
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < ba.length(); i++)
        if (ba.IsValid(i) && ba.Value(i)) idx.push_back(i);
    return EagerDataFrame(take_rows(table_, idx));
}

EagerDataFrame EagerDataFrame::with_column(const std::string& name,
                                            const ExprPtr& expr) const {
    auto col = eval_expr(expr);
    auto fld = arrow::field(name, col->type());
    int i = table_->schema()->GetFieldIndex(name);
    auto t = (i >= 0) ? table_->SetColumn(i, fld, col).ValueOrDie()
                      : table_->AddColumn(table_->num_columns(), fld, col).ValueOrDie();
    return EagerDataFrame(t);
}

EagerDataFrame EagerDataFrame::sort(const std::vector<std::string>& columns,
                                     bool asc) const {
    auto ct = table_->CombineChunks().ValueOrDie();
    int64_t n = ct->num_rows();
    std::vector<int> ci;
    for (auto& name : columns) ci.push_back(ct->schema()->GetFieldIndex(name));

    std::vector<int64_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        for (int c : ci) {
            auto arr = ct->column(c)->chunk(0);
            auto sa = arr->GetScalar(a).ValueOrDie();
            auto sb = arr->GetScalar(b).ValueOrDie();
            int r = cmp_scalar(sa, sb);
            if (r != 0) return asc ? r < 0 : r > 0;
        }
        return false;
    });
    return EagerDataFrame(take_rows(ct, idx));
}

EagerDataFrame EagerDataFrame::head(int64_t n) const {
    return EagerDataFrame(table_->Slice(0, std::min(n, table_->num_rows())));
}

EagerDataFrame EagerDataFrame::group_by(const std::vector<std::string>& keys) const {
    EagerDataFrame df(table_);
    df.group_keys_ = keys;
    return df;
}

EagerDataFrame EagerDataFrame::aggregate(
        const std::vector<std::pair<std::string, ExprPtr>>& agg_exprs) const {
    if (group_keys_.empty())                                          
        throw std::runtime_error("aggregate requires prior group_by"); 

    auto ct = table_->CombineChunks().ValueOrDie();
    int64_t n = ct->num_rows();

    std::unordered_map<std::string, std::vector<int64_t>> groups;
    std::vector<std::string> order;
    for (int64_t i = 0; i < n; i++) {
        std::string key;
        for (auto& k : group_keys_) key += skey(ct->GetColumnByName(k)->chunk(0), i) + "|";
        if (!groups.count(key)) order.push_back(key);
        groups[key].push_back(i);
    }

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols;
    for (auto& k : group_keys_) {
        auto src = ct->GetColumnByName(k)->chunk(0);
        std::vector<int64_t> first_idx;
        for (auto& key : order) first_idx.push_back(groups[key][0]);
        fields.push_back(arrow::field(k, src->type()));
        cols.push_back(std::make_shared<arrow::ChunkedArray>(take_arr(src, first_idx)));
    }

    for (auto& [out_name, expr] : agg_exprs) {
        const Expr* e = expr.get();
        while (e && e->type == ExprType::Alias) e = e->child.get();
        if (!e || e->type != ExprType::Aggregation)
            throw std::runtime_error("expected aggregation expr");
        AggType at = e->agg_type;
        const Expr* src_expr = e->child.get();
        if (!src_expr || src_expr->type != ExprType::Column)
            throw std::runtime_error("expected column in agg");
        auto src = ct->GetColumnByName(src_expr->column_name)->chunk(0);

        auto out_type = (at == AggType::Count) ? arrow::int64()
                      : (at == AggType::Mean)  ? arrow::float64()
                      : src->type();
        std::unique_ptr<arrow::ArrayBuilder> b;
        chk(arrow::MakeBuilder(arrow::default_memory_pool(), out_type, &b));
        for (auto& key : order)
            chk(b->AppendScalar(*agg_group(src, groups[key], at)));
        fields.push_back(arrow::field(out_name, out_type));
        cols.push_back(std::make_shared<arrow::ChunkedArray>(b->Finish().ValueOrDie()));
    }
    return EagerDataFrame(arrow::Table::Make(arrow::schema(fields), cols));
}

EagerDataFrame EagerDataFrame::aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const {
    if (group_keys_.empty())
        throw std::runtime_error("aggregate requires prior group_by");
    std::vector<std::pair<std::string, ExprPtr>> exprs;
    for (auto& [c, fn] : agg_map) {
        auto e = col(c);
        if      (fn == "sum")   e = e.sum();      
        else if (fn == "mean")  e = e.mean();
        else if (fn == "count") e = e.count();
        else if (fn == "min")   e = e.min();
        else if (fn == "max")   e = e.max();
        else throw std::runtime_error("unknown agg: " + fn);
        exprs.push_back({c, e});
    }
    return aggregate(exprs);
}

EagerDataFrame EagerDataFrame::join(const EagerDataFrame& other,
                                     const std::vector<std::string>& on,
                                     const std::string& how) const {
    auto jt = parse_join_type(how);
    auto lt = table_->CombineChunks().ValueOrDie();
    auto rt = other.table_->CombineChunks().ValueOrDie();
    int64_t ln = lt->num_rows(), rn_ = rt->num_rows();
    std::set<std::string> on_set(on.begin(), on.end());

    std::unordered_map<std::string, std::vector<int64_t>> rmap;
    for (int64_t j = 0; j < rn_; j++) {
        std::string key;
        for (auto& k : on) key += skey(rt->GetColumnByName(k)->chunk(0), j) + "|";
        rmap[key].push_back(j);
    }

    std::vector<int64_t> li, ri;
    std::vector<bool> rm(rn_, false);
    for (int64_t i = 0; i < ln; i++) {
        std::string key;
        for (auto& k : on) key += skey(lt->GetColumnByName(k)->chunk(0), i) + "|";
        auto it = rmap.find(key);
        if (it != rmap.end())
            for (auto j : it->second) { li.push_back(i); ri.push_back(j); rm[j] = true; }
        else if (jt == JoinType::Left || jt == JoinType::Outer)
            { li.push_back(i); ri.push_back(-1); }
    }
    if (jt == JoinType::Right || jt == JoinType::Outer)
        for (int64_t j = 0; j < rn_; j++)
            if (!rm[j]) { li.push_back(-1); ri.push_back(j); }

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols;
    for (int c = 0; c < lt->num_columns(); c++) {
        fields.push_back(lt->schema()->field(c));
        cols.push_back(std::make_shared<arrow::ChunkedArray>(
            take_arr(lt->column(c)->chunk(0), li)));
    }
    for (int c = 0; c < rt->num_columns(); c++) {
        if (on_set.count(rt->schema()->field(c)->name())) continue;
        fields.push_back(rt->schema()->field(c));
        cols.push_back(std::make_shared<arrow::ChunkedArray>(
            take_arr(rt->column(c)->chunk(0), ri)));
    }
    return EagerDataFrame(arrow::Table::Make(arrow::schema(fields), cols));
}

} 