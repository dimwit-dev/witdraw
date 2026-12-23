package witdraw.examples.stan

import dimwit.*
import dimwit.stats.*
import witdraw.*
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

  class AR1Likelihood(
      alpha: Tensor0[Float32],
      beta: Tensor0[Float32],
      sigma: Tensor0[Float32],
      n: Int,
      y0: Tensor0[Float32] = Tensor0(0f)
  ) extends MultivariateDistribution[Time, Float32]:

    override def logProb(y: Tensor1[Time, Float32]): Tensor0[LogProb] =
      val len = y.shape(Axis[Time])
      val yLag = y.select(Axis[Time].at(0 until len - 1)) // y[1 .. N-1]
      val yLead = y.select(Axis[Time].at(1 until len)) // y[2 .. N]
      Normal.isotropic(alpha +! (beta *! yLag), sigma).logProb(yLead)

    override def sample(key: Key): Tensor1[Time, Float32] =
      val values = key
        .split(n - 1)
        .scanLeft(y0) { (yPrev, k) =>
          // all scalars here, so plain + / * (not the broadcasting +! / *!)
          Normal.isotropic(alpha + beta * yPrev, sigma).sample(k)
        }
      stack(values, Axis[Time]) // length 1 + (n - 1) = n

  /** The AR(1) model: priors on alpha, beta and sigma, and the series y. */
  object ar1 extends Model:
    object Alpha extends Site[Tensor0[Float32]] // intercept
    object Beta extends Site[Tensor0[Float32]] // autoregressive coefficient
    object Sigma extends Site[Tensor0[Float32]] // innovation scale (> 0)
    object Y extends Site[Tensor1[Time, Float32]] // the full observed series

    private def samplePriors(using ProbContext) =
      val alpha = Alpha ~ Normal(Tensor0(0f), Tensor0(100f))
      val beta = Beta ~ Normal(Tensor0(0f), Tensor0(100f))
      val sigma = Sigma ~ HalfCauchy(Tensor0(0f), Tensor0(25f))
      (alpha = alpha, beta = beta, sigma = sigma)

    def apply(n: Int, y0: Tensor0[Float32] = Tensor0(0f))(using ProbContext) =
      val ps = samplePriors
      val y = Y ~ AR1Likelihood(ps.alpha, ps.beta, ps.sigma, n, y0)
      (alpha = ps.alpha, beta = ps.beta, sigma = ps.sigma, y = y)

    /** The model conditioned on an observed series — the idiomatic entry point
      * for inference.
      */
    def observed(y: Tensor1[Time, Float32])(using ProbContext) =
      observe(Y := y)(apply(y.shape(Axis[Time])))

    /** The latent sites of the model observed on `y`. `sigma` stays positive, as
      * `Latent` reads off its HalfCauchy prior.
      */
    def latent(y: Tensor1[Time, Float32]) =
      Latent.discover(observed(y))

    // -- Generative helpers -------------------------------------------------

    /** Roll the recursion forward for fixed parameters (e.g. posterior draws) —
      * useful for forecasting from the tail of an observed series.
      */
    def simulate(params: AR1Params, n: Int, y0: Tensor0[Float32])(
        key: Key
    ): Tensor1[Time, Float32] =
      AR1Likelihood(params.alpha, params.beta, params.sigma, n, y0).sample(key)

    def generate(n: Int, y0: Tensor0[Float32] = Tensor0(0f))(
        key: Key
    ): (params: AR1Params, path: Tensor1[Time, Float32]) =
      val r = ForwardSampler.run(key)(apply(n, y0))
      (params = (alpha = r.alpha, beta = r.beta, sigma = r.sigma), path = r.y)

  // -- Runnable example --------------------------------------------------

  /** Plot a handful of simulated AR(1) paths:
    *
    *   - four "free" draws from the process — no data, `ar1.Y` left free so
    *     [[ForwardSampler]] rolls the recursion forward from the process mean;
    *   - one path whose initial value `y[1]` is *observed* far from the mean
    *     (the Stan model likewise conditions on `y[1]`), which then relaxes
    *     back toward it.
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
