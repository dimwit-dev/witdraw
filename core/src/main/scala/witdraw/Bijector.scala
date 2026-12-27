package witdraw

import dimwit.*

/** A differentiable bijection between an unconstrained value `z` and a value
  * `x` in a constrained space, with the log-determinant of its Jacobian.
  *
  * It describes the space of `x` as the image of all `z`: to give a
  * distribution of your own a support that witdraw does not know, write one
  * for a [[Support.Custom]]. If `x` has a density, that of `z` is
  * `logDensity(forward(z)) + logDetJac(z)`.
  *
  * The standard ones, and which one inference uses for which support, are in
  * [[witdraw.inference.Bijectors]].
  */
trait Bijector[Z, X]:
  /** The unconstrained value `z` to the constrained value `x`. */
  def forward(z: Z): X

  /** The constrained value `x` to the unconstrained value `z`. */
  def inverse(x: X): Z

  /** `log |det ∂forward/∂z|` at `z`. */
  def logDetJac(z: Z): Tensor0[Float32]
