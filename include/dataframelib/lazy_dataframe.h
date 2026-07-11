#pragma once

#include <memory>
#include <string>
#include <vector>
#include <set>
#include "dag_node.h"
#include "eager_dataframe.h"
#include "expression.h"

namespace dataframelib {

class LazyDataFrame {
public:
    LazyDataFrame() = default;
    explicit LazyDataFrame(DagNode::Ptr root);

    LazyDataFrame select(const std::vector<std::string>& columns) const;
    LazyDataFrame filter(const ExprPtr& predicate) const;
    LazyDataFrame with_column(const std::string& name, const ExprPtr& expr) const;
    LazyDataFrame group_by(const std::vector<std::string>& keys) const;

    // Both aggregate syntaxes
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, ExprPtr>>& agg_exprs) const;
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const;

    LazyDataFrame join(const LazyDataFrame& other,
                       const std::vector<std::string>& on,
                       const std::string& how = "inner") const;
    LazyDataFrame sort(const std::vector<std::string>& columns, bool ascending = true) const;
    LazyDataFrame head(int64_t n) const;

    EagerDataFrame collect() const;
    void sink_csv(const std::string& path) const;
    void sink_parquet(const std::string& path) const;
    void explain(const std::string& path) const;

    DagNode::Ptr root() const { return root_; }

private:
    DagNode::Ptr root_;
    std::vector<std::string> pending_group_keys_;

    static EagerDataFrame execute(const DagNode::Ptr& node);
    static void emit_dot(const DagNode::Ptr& node, std::ostream& os, std::set<int>& visited);
};

} 