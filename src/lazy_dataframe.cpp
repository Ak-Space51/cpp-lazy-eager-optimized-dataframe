#include "../include/dataframelib/lazy_dataframe.h"
#include "../include/dataframelib/query_optimizer.h"
#include "../include/dataframelib/io.h"
#include <fstream>

namespace dataframelib {

LazyDataFrame::LazyDataFrame(DagNode::Ptr root) : root_(std::move(root)) {}

#define MAKE_NODE(ntype) \
    auto n = std::make_shared<DagNode>(); \
    n->id = DagNode::next_id(); n->type = DagNodeType::ntype; \
    n->inputs = {root_};

LazyDataFrame LazyDataFrame::select(const std::vector<std::string>& cols) const {
    MAKE_NODE(Select); n->select_names = cols; return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::filter(const ExprPtr& pred) const {
    MAKE_NODE(Filter); n->predicate = pred; return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::with_column(const std::string& name,
                                          const ExprPtr& expr) const {
    MAKE_NODE(WithColumn); n->new_col_name = name; n->new_col_expr = expr;
    return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::group_by(const std::vector<std::string>& keys) const {
    LazyDataFrame ldf(root_);
    ldf.pending_group_keys_ = keys;
    return ldf;
}
LazyDataFrame LazyDataFrame::aggregate(
        const std::vector<std::pair<std::string, ExprPtr>>& aggs) const {
    auto n = std::make_shared<DagNode>();
    n->id = DagNode::next_id();
    n->type = DagNodeType::GroupByAggregate;
    n->inputs = {root_};
    n->group_keys = pending_group_keys_;
    n->agg_exprs = aggs;
    return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const {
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
LazyDataFrame LazyDataFrame::join(const LazyDataFrame& other,
                                   const std::vector<std::string>& on,
                                   const std::string& how) const {
    auto n = std::make_shared<DagNode>();
    n->id = DagNode::next_id();
    n->type = DagNodeType::Join;
    n->inputs = {root_, other.root_};
    n->join_on = on;
    n->join_type = parse_join_type(how);
    return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::sort(const std::vector<std::string>& cols,
                                   bool asc) const {
    MAKE_NODE(Sort); n->sort_columns = cols; n->sort_ascending = asc;
    return LazyDataFrame(n);
}
LazyDataFrame LazyDataFrame::head(int64_t count) const {
    MAKE_NODE(Head); n->head_n = count; return LazyDataFrame(n);
}
#undef MAKE_NODE

EagerDataFrame LazyDataFrame::execute(const DagNode::Ptr& node) {
    auto load = [&](const DagNode::Ptr& nd) {
        auto tbl = (nd->type == DagNodeType::ScanCSV)
                    ? detail::read_csv_to_table(nd->scan_path)
                    : detail::read_parquet_to_table(nd->scan_path);
        if (!nd->scan_columns.empty()) {
            std::vector<int> idx;
            for (auto& c : nd->scan_columns) {
                int i = tbl->schema()->GetFieldIndex(c);
                if (i >= 0) idx.push_back(i);
            }
            tbl = tbl->SelectColumns(idx).ValueOrDie();
        }
        return EagerDataFrame(tbl);
    };

    switch (node->type) {
    case DagNodeType::ScanCSV:
    case DagNodeType::ScanParquet:    return load(node);
    case DagNodeType::Filter:         return execute(node->inputs[0]).filter(node->predicate);
    case DagNodeType::Select:         return execute(node->inputs[0]).select(node->select_names);
    case DagNodeType::WithColumn:     return execute(node->inputs[0]).with_column(node->new_col_name, node->new_col_expr);
    case DagNodeType::Sort:           return execute(node->inputs[0]).sort(node->sort_columns, node->sort_ascending);
    case DagNodeType::Head:           return execute(node->inputs[0]).head(node->head_n);
    case DagNodeType::GroupByAggregate:
        return execute(node->inputs[0]).group_by(node->group_keys).aggregate(node->agg_exprs);
    case DagNodeType::Join:
        return execute(node->inputs[0]).join(execute(node->inputs[1]),
                                             node->join_on, join_type_str(node->join_type));
    }
    throw std::runtime_error("unknown node type");
}

EagerDataFrame LazyDataFrame::collect() const {
    return execute(QueryOptimizer::optimize(root_));
}
void LazyDataFrame::sink_csv(const std::string& p)     const { collect().write_csv(p); }
void LazyDataFrame::sink_parquet(const std::string& p)  const { collect().write_parquet(p); }

void LazyDataFrame::emit_dot(const DagNode::Ptr& node,
                              std::ostream& os, std::set<int>& vis) {
    if (!node || vis.count(node->id)) return;
    vis.insert(node->id);
    os << "  n" << node->id << " [label=\"" << node->label() << "\"];\n";
    for (auto& inp : node->inputs) {
        if (!inp) continue;
        emit_dot(inp, os, vis);
        os << "  n" << inp->id << " -> n" << node->id << ";\n";
    }
}

void LazyDataFrame::explain(const std::string& path) const {
    auto opt = QueryOptimizer::optimize(root_);
    std::string dot_path = path + ".dot";
    { std::ofstream f(dot_path);
      f << "digraph Plan {\n  rankdir=BT;\n";
      std::set<int> vis; emit_dot(opt, f, vis);
      f << "}\n"; }
    std::string cmd = "dot -Tpng " + dot_path + " -o " + path;
    std::system(cmd.c_str());
}

} 