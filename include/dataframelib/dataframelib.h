#pragma once

#ifndef ARROW_THROW_NOT_OK
#define ARROW_THROW_NOT_OK(s) do { \
    ::arrow::Status _st = (s); \
    if (!_st.ok()) throw std::runtime_error(_st.ToString()); \
  } while (0)
#endif

#include "expression.h"
#include "eager_dataframe.h"
#include "lazy_dataframe.h"
#include "query_optimizer.h"
#include "io.h"