#pragma once

#include <memory>
#include <string>
#include <vector>
#include <set>
#include "expression.h"

namespace dataframelib {

enum class DagNodeType {
    ScanCSV, ScanParquet, Filter, Select, WithColumn,
    GroupByAggregate, Join, Sort, Head
};

enum class JoinType { Inner, Left, Right, Outer };

JoinType parse_join_type(const std::string& s);
std::string join_type_str(JoinType jt);

struct DagNode {
    using Ptr = std::shared_ptr<DagNode>;

    int id = 0;
    DagNodeType type = DagNodeType::ScanCSV;
    std::vector<Ptr> inputs;

    // Scan
    std::string scan_path;
    std::vector<std::string> scan_columns;

    // Filter
    ExprPtr predicate;

    // Select
    std::vector<std::string> select_names;

    // WithColumn
    std::string new_col_name;
    ExprPtr new_col_expr;

    // GroupBy 
    std::vector<std::string> group_keys;
    std::vector<std::pair<std::string, ExprPtr>> agg_exprs;

    // Join
    std::vector<std::string> join_on;
    JoinType join_type = JoinType::Inner;

    // Sort
    std::vector<std::string> sort_columns;
    bool sort_ascending = true;

    // Head
    int64_t head_n = 0;

    std::string label() const;
    std::set<std::string> required_columns() const;
    Ptr clone() const;
    static int next_id();
};

} 