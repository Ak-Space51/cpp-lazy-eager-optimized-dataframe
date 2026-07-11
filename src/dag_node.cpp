#include "../include/dataframelib/dag_node.h"
#include <atomic>
#include <algorithm>

namespace dataframelib {

static std::atomic<int> g_id{0};
int DagNode::next_id() { return g_id++; }

JoinType parse_join_type(const std::string& s) {
    if (s == "left")  return JoinType::Left;
    if (s == "right") return JoinType::Right;
    if (s == "outer") return JoinType::Outer;
    return JoinType::Inner;
}

std::string join_type_str(JoinType jt) {
    switch (jt) {
        case JoinType::Left:  return "left";
        case JoinType::Right: return "right";
        case JoinType::Outer: return "outer";
        default:              return "inner";
    }
}

std::string DagNode::label() const {
    switch (type) {
        case DagNodeType::ScanCSV:          return "ScanCSV\\n" + scan_path;
        case DagNodeType::ScanParquet:      return "ScanParquet\\n" + scan_path;
        case DagNodeType::Filter:           return "Filter";
        case DagNodeType::Select:           return "Select";
        case DagNodeType::WithColumn:       return "WithColumn(" + new_col_name + ")";
        case DagNodeType::GroupByAggregate: return "GroupByAggregate";
        case DagNodeType::Join:             return "Join(" + join_type_str(join_type) + ")";
        case DagNodeType::Sort:             return "Sort";
        case DagNodeType::Head:             return "Head(" + std::to_string(head_n) + ")";
    }
    return "?";
}

std::set<std::string> DagNode::required_columns() const {
    std::set<std::string> s;
    if (predicate) { auto c = predicate->referenced_columns(); s.insert(c.begin(), c.end()); }
    if (new_col_expr) { auto c = new_col_expr->referenced_columns(); s.insert(c.begin(), c.end()); }
    for (auto& [n, e] : agg_exprs) { auto c = e->referenced_columns(); s.insert(c.begin(), c.end()); }
    s.insert(group_keys.begin(), group_keys.end());
    s.insert(select_names.begin(), select_names.end());
    s.insert(sort_columns.begin(), sort_columns.end());
    s.insert(join_on.begin(), join_on.end());
    return s;
}

DagNode::Ptr DagNode::clone() const {
    auto c = std::make_shared<DagNode>(*this);
    if (c->predicate) c->predicate = c->predicate->clone();
    if (c->new_col_expr) c->new_col_expr = c->new_col_expr->clone();
    for (auto& [n, e] : c->agg_exprs) e = e->clone();
    for (auto& inp : c->inputs) inp = inp->clone();
    return c;
}

} 