#ifndef RWKV7_ALT_RECURRENT_PROTO_H_
#define RWKV7_ALT_RECURRENT_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(RWKV7AltRecurrent)
    .INPUT(r, ge::TensorType::ALL())
    .INPUT(w, ge::TensorType::ALL())
    .INPUT(k, ge::TensorType::ALL())
    .INPUT(v, ge::TensorType::ALL())
    .INPUT(kk, ge::TensorType::ALL())
    .INPUT(a, ge::TensorType::ALL())
    .OPTIONAL_INPUT(initial_state, ge::TensorType::ALL())
    .OUTPUT(out, ge::TensorType::ALL())
    .OUTPUT(final_state, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(RWKV7AltRecurrent);

}

#endif
