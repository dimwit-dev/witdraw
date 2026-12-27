package witdraw.examples.stan

import dimwit.*
import dimwit.stats.*
import witdraw.*
import witdraw.repeat.Markov
import witdraw.inference.Latent
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}

object AR1:

  private val pathsSpec = VegaPlot.fromResource("witdraw/examples/ar1.vl.json")

  trait Time derives Label // the index n = 1..N

  /** Values of the three parameters, e.g. the true values to simulate from. */
  type AR1Params = (
      alpha: Tensor0[Float32],
      beta: Tensor0[Float32],
      sigma: Tensor0[Float32]
  )

  /** The AR(1) model: every value depends linearly on the one before it,
    * {{{
    * y_t ~ Normal(alpha + beta * y_(t-1), sigma)
    * }}}
    * As in the Stan model, the first value, `y0`, is not modelled but given:
    * the sites are the values after it.
    */
  object ar1 extends Model:
    object Alpha extends Site[Tensor0[Float32]] // intercept
    object Beta extends Site[Tensor0[Float32]] // autoregressive coefficient
    object Sigma extends Site[Tensor0[Float32]] // innovation scale (> 0)
    object step extends Markov[Time], Model:
      object Y extends Site[Tensor0[Float32]] // the value at one time

    /** The `n` values after `y0`. */
    def apply(n: Int, y0: Tensor0[Float32] = Tensor0(0f))(using ProbContext) =
      val alpha = Alpha ~ Normal(0f, 100f)
      val beta = Beta ~ Normal(0f, 100f)
      val sigma = Sigma ~ HalfCauchy(0f, 25f)
      val path = step.chain(Axis[Time] -> n)(
        first = (y = step.Y ~ Normal(alpha + beta * y0, sigma)),
        next = (y = step.Y ~ Normal(alpha + beta * step.prev(step.Y), sigma))
      )
      (alpha = alpha, beta = beta, sigma = sigma, y = path.y)

    /** The model conditioned on an observed series, given its first value: the
      * idiomatic entry point for inference.
      */
    def observed(y: Tensor1[Time, Float32])(using ProbContext) =
      val n = y.shape(Axis[Time])
      observe(step.Y := y.select(Axis[Time].at(1 until n))):
        apply(n - 1, y0 = y.select(Axis[Time].at(0)))

    /** The latent sites of the model observed on `y`. `sigma` stays positive, as
      * `Latent` reads off its HalfCauchy prior.
      */
    def latent(y: Tensor1[Time, Float32]) =
      Latent.discover(observed(y))

    // -- Generative helpers -------------------------------------------------

    /** A series of `n` values that starts with `y0`, for fixed parameters (e.g.
      * posterior draws): useful for forecasting from the tail of an observed
      * series.
      */
    def simulate(params: AR1Params, n: Int, y0: Tensor0[Float32])(
        key: Key
    ): Tensor1[Time, Float32] =
      val r = ForwardSampler.run(key):
        observe(Alpha := params.alpha, Beta := params.beta, Sigma := params.sigma):
          apply(n - 1, y0)
      startingWith(y0, r.y)

    /** Parameters from their priors, and a series of `n` values that starts
      * with `y0`.
      */
    def generate(n: Int, y0: Tensor0[Float32] = Tensor0(0f))(
        key: Key
    ): (params: AR1Params, path: Tensor1[Time, Float32]) =
      val r = ForwardSampler.run(key)(apply(n - 1, y0))
      (params = (alpha = r.alpha, beta = r.beta, sigma = r.sigma), path = startingWith(y0, r.y))

    private def startingWith(y0: Tensor0[Float32], rest: Tensor1[Time, Float32]) =
      concatenate(stack(Seq(y0), Axis[Time]), rest, Axis[Time])

  // -- Runnable example --------------------------------------------------

  /** Plot a handful of simulated AR(1) paths:
    *
    *   - four "free" draws from the process, started at the process mean;
    *   - one path whose given first value `y[1]` is far from the mean (the
    *     Stan model likewise conditions on `y[1]`), which then relaxes back
    *     toward it.
    *
    * Opens the plots in the desktop browser.
    */
  @main
  def ar1Simulations(): Unit =
    import ar1.{Alpha, Beta, Sigma}
    dimwit.initialize()

    val n = 160
    val alpha = 1f
    val beta = 0.7f // |beta| < 1 → stationary, so the paths stay comparable
    val sigma = 1f
    val processMean = alpha / (1f - beta) // ≈ 3.33

    val params: AR1Params =
      (alpha = Tensor0(alpha), beta = Tensor0(beta), sigma = Tensor0(sigma))

    // Four series with no observation: pure draws from the process, each
    // started at the process mean so they are directly comparable.
    val nFree = 4
    val freePaths =
      Key(1L)
        .split(nFree)
        .map(k => ar1.simulate(params, n, Tensor0(processMean))(k))

    // One series where y[1] is observed to be 15 (well off the mean); the
    // path then relaxes back toward the process mean.
    val observedPath = ar1.simulate(params, n, Tensor0(15f))(Key(99L))

    // Show the inference entry point runs on that "observed" series.
    val posterior = ar1.latent(observedPath)
    val atTruth = posterior.initWith(
      Alpha := params.alpha,
      Beta := params.beta,
      Sigma := params.sigma
    )
    println(
      f"log density of the observed series under the model: ${posterior.modelLogDensity(atTruth).item}%.1f"
    )

    val named =
      freePaths.zipWithIndex.map((p, i) => s"free draw $i" -> p.toArray) :+
        ("observed y[1] = 15" -> observedPath.toArray)

    val points =
      for
        (name, ys) <- named
        (y, i) <- ys.toSeq.zipWithIndex
      yield (series = name, n = i, y = y)

    pathsSpec.plot(
      _.title := f"AR(1): alpha=$alpha, beta=$beta, sigma=$sigma",
      _.data.values := points
    )
