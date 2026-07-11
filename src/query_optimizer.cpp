#include "../include/dataframelib/query_optimizer.h"
#include <algorithm>

namespace dataframelib {

static void chk(const arrow::Status& s) {
    if (!s.ok()) throw std::runtime_error(s.ToString());
}

DagNode::Ptr QueryOptimizer::optimize(const DagNode::Ptr& root) {
    auto p = root->clone();
    p = predicate_pushdown(p);
    p = projection_pushdown(p);
    p = constant_folding(p);
    p = expression_simplification(p);
    p = limit_pushdown(p);
    return p;
}

// pushdown
DagNode::Ptr QueryOptimizer::predicate_pushdown(const DagNode::Ptr& n) {
    if (!n) return n;
    for (auto& i : n->inputs) i = predicate_pushdown(i);
    if (n->type != DagNodeType::Filter || n->inputs.empty()) return n;
    auto& ch = n->inputs[0];

    if (ch->type == DagNodeType::Select) {
        auto pc = n->predicate->referenced_columns();
        std::set<std::string> ss(ch->select_names.begin(), ch->select_names.end());
        bool ok = true;
        for (auto& c : pc) if (!ss.count(c)) { ok = false; break; }
        if (ok) {
            auto f = std::make_shared<DagNode>();
            f->id = DagNode::next_id(); f->type = DagNodeType::Filter;
            f->predicate = n->predicate; f->inputs = {ch->inputs[0]};
            ch->inputs[0] = f; return ch;
        }
    }
    if (ch->type == DagNodeType::Sort) {
        auto f = std::make_shared<DagNode>();
        f->id = DagNode::next_id(); f->type = DagNodeType::Filter;
        f->predicate = n->predicate; f->inputs = {ch->inputs[0]};
        ch->inputs[0] = f; return ch;
    }
    if (ch->type == DagNodeType::Filter) {
        ch->predicate = ch->predicate & n->predicate; return ch;
    }
    return n;
}

// pushdown (top-down) 
static void push_proj(const DagNode::Ptr& n,
                      const std::set<std::string>& need) {
    if (!n) return;
    switch (n->type) {
    case DagNodeType::ScanCSV:
    case DagNodeType::ScanParquet:
        n->scan_columns = need.empty() ? std::vector<std::string>{}
                        : std::vector<std::string>(need.begin(), need.end());
        return;
    case DagNodeType::Select: {
        std::set<std::string> c(n->select_names.begin(), n->select_names.end());
        if (!n->inputs.empty()) push_proj(n->inputs[0], c); return;
    }
    case DagNodeType::GroupByAggregate: {
        std::set<std::string> c(n->group_keys.begin(), n->group_keys.end());
        for (auto& [nm, e] : n->agg_exprs)
            for (auto& col : e->referenced_columns()) c.insert(col);
        if (!n->inputs.empty()) push_proj(n->inputs[0], c); return;
    }
    case DagNodeType::Join:
        if (n->inputs.size() >= 2) { push_proj(n->inputs[0], {}); push_proj(n->inputs[1], {}); }
        return;
    case DagNodeType::Filter: {
        if (need.empty()) { if (!n->inputs.empty()) push_proj(n->inputs[0], {}); return; }
        auto c = need;
        if (n->predicate) for (auto& col : n->predicate->referenced_columns()) c.insert(col);
        if (!n->inputs.empty()) push_proj(n->inputs[0], c); return;
    }
    case DagNodeType::WithColumn: {
        if (need.empty()) { if (!n->inputs.empty()) push_proj(n->inputs[0], {}); return; }
        auto c = need; c.erase(n->new_col_name);
        if (n->new_col_expr) for (auto& col : n->new_col_expr->referenced_columns()) c.insert(col);
        if (!n->inputs.empty()) push_proj(n->inputs[0], c); return;
    }
    case DagNodeType::Sort: {
        if (need.empty()) { if (!n->inputs.empty()) push_proj(n->inputs[0], {}); return; }
        auto c = need; for (auto& s : n->sort_columns) c.insert(s);
        if (!n->inputs.empty()) push_proj(n->inputs[0], c); return;
    }
    case DagNodeType::Head:
        if (!n->inputs.empty()) push_proj(n->inputs[0], need); return;
    }
}
DagNode::Ptr QueryOptimizer::projection_pushdown(const DagNode::Ptr& r) {
    push_proj(r, {}); return r;
}


ExprPtr QueryOptimizer::try_fold(const ExprPtr& e) {
    if (!e || !e->is_constant() || e->type == ExprType::Literal) return e;
    try {
        arrow::Int32Builder ib; chk(ib.Append(0));
        auto batch = arrow::RecordBatch::Make(
            arrow::schema({arrow::field("_d", arrow::int32())}), 1, {ib.Finish().ValueOrDie()});
        auto d = e->evaluate(batch);
        if (!d.ok()) return e;
        auto arr = d.ValueOrDie().make_array();
        if (arr->length() == 0 || !arr->IsValid(0)) return e;
        auto sc = arr->GetScalar(0).ValueOrDie();
        auto f = std::make_shared<Expr>(); f->type = ExprType::Literal;
        switch (sc->type->id()) {
            case arrow::Type::INT32:  f->literal_value = std::static_pointer_cast<arrow::Int32Scalar>(sc)->value; break;
            case arrow::Type::INT64:  f->literal_value = std::static_pointer_cast<arrow::Int64Scalar>(sc)->value; break;
            case arrow::Type::FLOAT:  f->literal_value = std::static_pointer_cast<arrow::FloatScalar>(sc)->value; break;
            case arrow::Type::DOUBLE: f->literal_value = std::static_pointer_cast<arrow::DoubleScalar>(sc)->value; break;
            case arrow::Type::BOOL:   f->literal_value = std::static_pointer_cast<arrow::BooleanScalar>(sc)->value; break;
            case arrow::Type::STRING: f->literal_value = std::static_pointer_cast<arrow::StringScalar>(sc)->value->ToString(); break;
            default: return e;
        }
        return f;
    } catch (...) { return e; }
}
DagNode::Ptr QueryOptimizer::constant_folding(const DagNode::Ptr& n) {
    if (!n) return n;
    for (auto& i : n->inputs) i = constant_folding(i);
    if (n->predicate) n->predicate = try_fold(n->predicate);
    if (n->new_col_expr) n->new_col_expr = try_fold(n->new_col_expr);
    for (auto& [nm, e] : n->agg_exprs) e = try_fold(e);
    return n;
}


static bool is_zero(const ExprPtr& e) {
    if (!e || e->type != ExprType::Literal) return false;
    return std::visit([](auto&& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T,bool>) return v == T(0);
        return false;
    }, e->literal_value);
}
static bool is_one(const ExprPtr& e) {
    if (!e || e->type != ExprType::Literal) return false;
    return std::visit([](auto&& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T,bool>) return v == T(1);
        return false;
    }, e->literal_value);
}
ExprPtr QueryOptimizer::simplify(const ExprPtr& expr) {
    if (!expr) return expr;
    auto e = expr->clone();
    if (e->left) e->left = simplify(e->left);
    if (e->right) e->right = simplify(e->right);
    if (e->child) e->child = simplify(e->child);
    if (e->type != ExprType::BinaryOp) return e;
    switch (e->binary_op) {
        case BinaryOpType::Add: if (is_zero(e->left)) return e->right; if (is_zero(e->right)) return e->left; break;
        case BinaryOpType::Sub: if (is_zero(e->right)) return e->left; break;
        case BinaryOpType::Mul:
            if (is_one(e->left)) return e->right; if (is_one(e->right)) return e->left;
            if (is_zero(e->left)) return e->left; if (is_zero(e->right)) return e->right; break;
        case BinaryOpType::Div: if (is_one(e->right)) return e->left; break;
        default: break;
    }
    return e;
}
DagNode::Ptr QueryOptimizer::expression_simplification(const DagNode::Ptr& n) {
    if (!n) return n;
    for (auto& i : n->inputs) i = expression_simplification(i);
    if (n->predicate) n->predicate = simplify(n->predicate);
    if (n->new_col_expr) n->new_col_expr = simplify(n->new_col_expr);
    for (auto& [nm, e] : n->agg_exprs) e = simplify(e);
    return n;
}


DagNode::Ptr QueryOptimizer::limit_pushdown(const DagNode::Ptr& n) {
    if (!n) return n;
    for (auto& i : n->inputs) i = limit_pushdown(i);
    if (n->type == DagNodeType::Head && !n->inputs.empty()) {
        auto& ch = n->inputs[0];
        if (ch->type == DagNodeType::Select || ch->type == DagNodeType::WithColumn) {
            auto h = std::make_shared<DagNode>();
            h->id = DagNode::next_id(); h->type = DagNodeType::Head;
            h->head_n = n->head_n; h->inputs = {ch->inputs[0]};
            ch->inputs[0] = h; return ch;
        }
    }
    return n;
}

void QueryOptimizer::collect_needed(const DagNode::Ptr&, std::set<std::string>&) {}

} 