package witdraw

import dimwit.*
import dimwit.stats.*
import witdraw.inference.Latent
import scala.collection.mutable

import NormalModel.*

class ProbContextSuite extends munit.FunSuite:

  override def beforeAll(): Unit = dimwit.initialize()

  test("ForwardSampler is deterministic in the key and composes sub-models"):
    val a = ForwardSampler.run(Key(1))(model)
    val b = ForwardSampler.run(Key(1))(model)
    val c = ForwardSampler.run(Key(2))(model)
    assertEquals(a.mu.item, b.mu.item)
    assertNotEquals(a.mu.item, c.mu.item)
    assert(a.sigma.item > 0f)

  test("ForwardSampler.sample runs the model once per key split from the key"):
    val draws = ForwardSampler.sample(Key(1), 3)(model)
    assertEquals(draws.size, 3)
    val expected = Key(1).split(3).map(k => ForwardSampler.run(k)(model).mu.item)
    draws.map(_.mu.item).zip(expected).foreach((a, b) => assertEqualsFloat(a, b, 1e-5f))
    assertEquals(draws.map(_.mu.item).distinct.size, 3)

  test("a constant of a model first used in ForwardSampler.sample stays usable"):
    object scaled extends Model:
      object X extends Site[Tensor0[Float32]]
      val scale = Tensor0(2f) + Tensor0(1f)
      def apply()(using ProbContext) = (x = X ~ Normal(Tensor0(0f), scale))
    // the object is initialised by the first run
    assertEquals(ForwardSampler.sample(Key(1), 3)(scaled()).size, 3)
    assertEquals(scaled.scale.item, 3f)

  test("stacked stacks the draws of a quantity along Draw"):
    val draws = ForwardSampler.sample(Key(1), 3)(model)
    val y: Tensor2[Draw, Sample, Float32] = draws.map(_.y).stacked
    assertEquals(y.shape, Shape(Axis[Draw] -> 3, Axis[Sample] -> n))
    assertEquals(y.select(Axis[Draw].at(1)).toArray.toSeq, draws(1).y.toArray.toSeq)

  test("stacked stacks a record of tensors field by field along Draw"):
    val draws = ForwardSampler.sample(Key(1), 3)(model)
    val s = draws.stacked
    val mu: Tensor1[Draw, Float32] = s.mu
    val y: Tensor2[Draw, Sample, Float32] = s.y
    assertEquals(mu.toArray.toSeq, draws.map(_.mu.item))
    assertEquals(y.shape, Shape(Axis[Draw] -> 3, Axis[Sample] -> n))
    val selected = draws.map(d => (sigma = d.sigma)).stacked
    assertEquals(selected.sigma.toArray.toSeq, draws.map(_.sigma.item))

  test("stacked needs every field of a record to be a tensor"):
    case class Location(mu: Tensor0[Float32])
    val draws = Seq((location = Location(Tensor0(1f)), y = Tensor0(2f)))
    // the error names the field type that is not a tensor
    assert(compileErrors("draws.stacked").contains("WithDraw[Location]"))

  test("ForwardSampler.sample over samples runs the model at each of them"):
    val latent = Latent.discover(observe(Y := yData)(model))
    val starts = Key(4).split(5).map(latent.initRandom(_))
    val chain = inference.Chain(starts.map(_ -> ()), Key(0))
    val replicated = ForwardSampler.sample(Key(2), chain.samples): s =>
      observe(Mu := s.mu, Sigma := s.sigma)(model)
    assertEquals(replicated.size, 5)
    replicated.map(_.mu.item).zip(chain.samples.map(_.mu.item)).foreach((a, b) => assertEqualsFloat(a, b, 1e-5f))
    // y is drawn anew, not the data
    assert(replicated.exists(r => (r.y - yData).abs.max.item > 0f))

  test("ForwardSampler.sample keeps the model's result type, e.g. a case class or a bare tensor"):
    case class Location(mu: Tensor0[Float32], sigma: Tensor0[Float32])
    def withLocation(using ProbContext) =
      val p = prior
      (location = Location(p.mu, p.sigma), y = likelihood(p.mu, p.sigma))
    val draws = ForwardSampler.sample(Key(3), 4)(withLocation)
    val locations: Seq[Location] = draws.map(_.location)
    assert(locations.forall(_.sigma.item > 0f))
    val mus: Seq[Tensor0[Float32]] = ForwardSampler.sample(Key(3), 4)(prior.mu)
    assertEquals(mus.size, 4)

  test("ForwardSampler answers Randomness purely: the same key for a site, other keys for other sites"):
    def keys(using c: ProbContext) =
      val first = c.ask(Randomness(Mu))
      val mu = Mu ~ Normal(0f, 10f)
      (first, c.ask(Randomness(Mu)), c.ask(Randomness(Sigma)), mu)
    val (a, b, c, _) = ForwardSampler.run(Key(3))(keys)
    assertEquals(a, b)
    assertNotEquals(a, c)
    assertEquals(ModelScorer.runWithResult(observe(Mu := Tensor0(0f))(keys))._1._1, None)

  test("asking for Randomness changes no site's draw"):
    def asking(using c: ProbContext) =
      c.ask(Randomness(Sigma))
      prior
    val (x, y) = (ForwardSampler.run(Key(4))(asking), ForwardSampler.run(Key(4))(prior))
    assertEquals((x.mu.item, x.sigma.item), (y.mu.item, y.sigma.item))

  test("a model can be stored as a ProbProg value and run later"):
    val stored: ProbProg[Tensor0[Float32]] = model.mu
    assertEquals(
      ForwardSampler.run(Key(1))(stored).item,
      ForwardSampler.run(Key(1))(model).mu.item
    )

  test("observe fixes a site for the forward sampler"):
    val r = ForwardSampler.run(Key(1))(observe(Sigma := Tensor0(0.25f))(model))
    assertEquals(r.sigma.item, 0.25f)

  test("ModelScorer sums the log-densities of all sites"):
    val lp = ModelScorer.run:
      observe(Mu := Tensor0(0.3f), Sigma := Tensor0(1.5f), Y := yData):
        model
    assertEqualsFloat(lp.item, manualLogProb(0.3f, 1.5f), 1e-4f)

  test("observe nests, also around sub-models"):
    val lp = ModelScorer.run:
      observe(Mu := Tensor0(0.3f), Sigma := Tensor0(1.5f)):
        val p = prior
        observe(Y := yData)(likelihood(p.mu, p.sigma))
    assertEqualsFloat(lp.item, manualLogProb(0.3f, 1.5f), 1e-4f)

  test("the log-density is differentiable through handlers"):
    val logDensity = (p: (mu: Tensor0[Float32], sigma: Tensor0[Float32])) =>
      ModelScorer.run:
        observe(Y := yData, Mu := p.mu, Sigma := p.sigma)(model)
    val grad =
      Autodiff.grad(logDensity)((mu = Tensor0(0f), sigma = Tensor0(1f)))
    // d/dmu at mu = 0, sigma = 1: sum(y) - mu / 100
    assertEqualsFloat(grad.value.mu.item, 1.5f, 1e-4f)

  test("sites are identified by object, not by name"):
    object Other:
      object Mu extends Site[Tensor0[Float32]]
    val r = ForwardSampler.run(Key(1)):
      observe(Mu := Tensor0(5f)):
        (mine = Mu ~ Normal(0f, 1f), other = Other.Mu ~ Normal(0f, 1f))
    assertEquals(r.mine.item, 5f)
    assertNotEquals(r.other.item, 5f)

  test("a custom handler sees every statement of its block"):
    val seen = mutable.ListBuffer.empty[String]
    def recordSites[A](block: ProbProg[A])(using outer: ProbContext): A =
      block(using
        new Handler(outer):
          def sample[T <: Tuple, V](
              s: SampleStatement[T, V]
          ): Tensor[T, V] =
            seen += s"${s.site.name}${
                if s.value.isDefined then "=obs" else ""
              }"
            outer.sample(s)
      )
    ForwardSampler.run(Key(1))(recordSites(observe(Y := yData)(model)))
    assertEquals(seen.toList, List("Mu", "Sigma", "Y=obs"))

  test("errors: unknown observation, double observe"):
    intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(1))(observe(Y := yData)(prior))
    intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(1))(
        observe(Y := yData)(observe(Y := yData)(model))
      )
    intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(1))(
        observe(Mu := Tensor0(0f), Mu := Tensor0(1f))(model)
      )

  test("errors: free site in ModelScorer, site sampled twice"):
    intercept[IllegalArgumentException]:
      ModelScorer.run(observe(Y := yData)(model))
    def twice(using ProbContext) = (Mu ~ Normal(0f, 1f), Mu ~ Normal(0f, 1f))
    intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(1))(observe(Mu := Tensor0(0f))(twice))
    intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(1))(withTrace(twice))

  test("withTrace records every site, its value and whether it was observed"):
    val (r, tr) =
      ForwardSampler.run(Key(1))(withTrace(observe(Y := yData)(model)))
    assertEquals(tr.sites, Seq(Mu, Sigma, Y))
    assertEquals(tr.latentSites, Seq(Mu, Sigma))
    assertEquals(tr.fixedSites, Seq(Y))
    assertEquals(tr(Mu).item, r.mu.item)
    val total = tr.entries.map(_.logProb).reduce(_ + _)
    assertEqualsFloat(total.item, manualLogProb(r.mu.item, r.sigma.item), 1e-3f)
