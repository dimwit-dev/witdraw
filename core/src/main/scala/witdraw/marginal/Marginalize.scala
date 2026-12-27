package witdraw
package marginal

import dimwit.*
import dimwit.tensortree.TensorTree

/** The program `model` with the given discrete sites summed out: it samples
  * the other sites, from their marginal distribution, e.g.
  * `p(theta, x) = sum_z p(theta, z, x)`. It is an ordinary program, so
  * inference needs to know nothing: [[witdraw.inference.Latent]] finds the other sites, and
  * NUTS, MAP or Laplace work on the posterior `p(theta | x)`.
  * {{{
  * def posterior(using ProbContext) = observe(Disasters := counts)(model(years))
  *
  * val latent = Latent.discover(marginalize(SwitchPoint)(posterior))
  * val chain = NUTS.adapt(latent, warmupKey, latent.init).sample(key, 1000)
  * }}}
  *
  * The program returns nothing: the model's result may hold the sites summed
  * out, which have no value here. To get them back, or to read the model's
  * result, use [[sampleLast]].
  *
  * A site summed out must have finitely many values, which must not depend on
  * the other sites: a `DiscreteUniform` with fixed bounds, a `Categorical` or a
  * `Bernoulli`. Outside plates, it must be scalar, and every log-density
  * evaluation runs the model once for each of its values, or each combination
  * of values of several sites. A site of a [[witdraw.repeat.Plate]] is summed out in every
  * item: N items with K values each cost K runs, not K^N, as the items are
  * independent. So only sites of the same item may depend on it: e.g. the
  * label of a data point is used for that data point only. The item may
  * contain plates and chains whose sites depend on it, but a site inside
  * these cannot be summed out yet.
  *
  * To [[intervene]] on a site, do so inside: `marginalize(Z)(intervene(X := x)(model))`.
  *
  * It is an error to give a site twice, a site the model never samples, a site
  * that has a value, e.g. an observed one, or a site of a plate that a site
  * outside the plate depends on.
  */
def marginalize(sites: SiteDef[?, ?]*)(model: ProbProg[Any])(using ProbContext): Unit =
  checkDistinct("marginalize", sites)
  withoutSites(sites.toList)(model)

/** Gets back the sites summed out for inference with [[marginalize]]: at each
  * draw of a chain, it draws them from their exact posterior given the
  * parameters and the data.
  * {{{
  * val samples = chain.samplesOf(key, sampleLast(SwitchPoint)(posterior))
  * samples.map(_.switchpoint)
  * }}}
  * Together, these are draws from the joint posterior,
  * `p(theta, z | x) = p(theta | x) p(z | theta, x)`.
  *
  * It is the program `model` with the given discrete sites sampled last, each
  * from its distribution given all other sites. The distribution of all sites
  * together is that of the model, written in another order, e.g.
  * `p(theta, x) p(z | theta, x)` for `p(theta) p(z) p(x | theta, z)`, and the
  * result is the model's. The order matters because a run draws each site
  * given only the sites before it: in `model`, `z` comes before the data `x`,
  * and would be drawn without regard to them.
  *
  * The sites must be such that [[marginalize]] can sum them out. As there, any
  * [[intervene]] goes inside.
  */
def sampleLast[A](sites: SiteDef[?, ?]*)(model: ProbProg[A])(using ProbContext): A =
  checkDistinct("sampleLast", sites)
  withSitesLast(sites.toList)(model)

/** `model` with the sites summed out one after the other, the last one first. */
private def withoutSites(sites: List[SiteDef[?, ?]])(model: ProbProg[Any])(using outer: ProbContext): Unit =
  sites match
    case Nil       => model
    case z :: rest => SumOut(z, withoutSites(rest)(model), outer).sendSites()

/** `p(others) p(z | others) p(rest | z, others)`: the first site with the rest
  * summed out, and then the rest, given the values so far.
  */
private def withSitesLast[A](sites: List[SiteDef[?, ?]])(model: ProbProg[A])(using outer: ProbContext): A =
  sites match
    case Nil       => model
    case z :: rest =>
      val values = SumOut(z, withoutSites(rest)(model), outer).sendSitesAndZ()
      // the sites in values have been sent out already
      withSitesLast(rest)(model)(using
        new ProbContext:
          def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
            values.get(statement.site) match
              case Some(v) => TensorTree.tensor[T, V](using statement.site.labels).fromPyTree(v)
              case None    => outer.sample(statement)
      )

private def checkDistinct(name: String, sites: Seq[SiteDef[?, ?]]): Unit =
  for (site, n) <- sites.groupMapReduce(identity)(_ => 1)(_ + _) if n > 1 do
    throw IllegalArgumentException(s"Site '${site.name}' is given more than once in the same $name.")
