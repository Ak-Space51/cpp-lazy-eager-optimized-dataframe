#pragma once

#include "dag_node.h"
#include "expression.h"

namespace dataframelib {

class QueryOptimizer {
public:
    static DagNode::Ptr optimize(const DagNode::Ptr& root);

    static DagNode::Ptr predicate_pushdown(const DagNode::Ptr& root);
    static DagNode::Ptr projection_pushdown(const DagNode::Ptr& root);
    static DagNode::Ptr constant_folding(const DagNode::Ptr& root);
    static DagNode::Ptr expression_simplification(const DagNode::Ptr& root);
    static DagNode::Ptr limit_pushdown(const DagNode::Ptr& root);

private:
    static ExprPtr try_fold(const ExprPtr& expr);
    static ExprPtr simplify(const ExprPtr& expr);
    static void collect_needed(const DagNode::Ptr& node, std::set<std::string>& needed);
};

} 