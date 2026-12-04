#ifndef MRA_KERNELS_H
#define MRA_KERNELS_H


/**
 * Collect all available kernels here
 */

#include "mra/kernels/compress.h"
#include "mra/kernels/fcoeffs.h"
#include "mra/kernels/project_2level.h"
#include "mra/kernels/gaxpy.h"
#include "mra/kernels/reconstruct.h"
#include "mra/kernels/multiply.h"
#include "mra/kernels/norm.h"
#include "mra/kernels/derivative.h"
#include "mra/kernels/simple_norm.h"
#include "mra/kernels/sup_bound.h"
#include "mra/kernels/convolution.h"
#include "mra/kernels/truncate.h"
#include "mra/kernels/inner_product.h"
#include "mra/kernels/transform_functions.h"
#include "mra/kernels/multiply_broadcast.h"
#include "mra/kernels/square.h"
#include "mra/kernels/merge.h"
#include "mra/kernels/concat.h"
#include "mra/kernels/multiply_compressed.h"
#include "mra/kernels/gradient_compressed.h"

#endif // MRA_KERNELS_H
