# Learnings — what building this actually taught me

This is the thought-process companion to the README and EXPERIMENTS log. Those
two files record *what* I ran and *what the numbers were*. This one records
*what I took away from it* — in particular one thread I care about, because it's
the clearest example I have of learning something by doing it before I read the
theory behind it.

## The short version

I built this GPT from scratch to understand decoder-only Transformers from the
ground up, and I learned a huge amount just from getting the plumbing right and
watching it train. But the thing I'm proudest of isn't the architecture — it's a
small scaling study I ran, where I bumped the model size and the dataset size
around and watched what happened. Then, later, I read the Kaplan *Scaling Laws*
paper, and the entire mathematical formulation in it described the exact
phenomenon I had already seen with my own eyes on a free Colab GPU. Reading it
felt less like learning something new and more like being handed the equations
for a thing I already had a physical feel for.

## What I actually found (and the part I had to get right)

I ran a little 2×2: two model sizes (10.7M and 19M params) against two corpus
sizes (1 MB and 5.6 MB). The full numbers are in [EXPERIMENTS.md](EXPERIMENTS.md).
The headline is an **asymmetry**, and it's worth stating carefully because it's
easy to remember it wrong:

- **Making the model bigger barely helped.** On the 5.6 MB corpus, going from
  10.7M to 19M params — nearly doubling the model — improved validation loss by
  a grand total of **0.009** (1.364 → 1.355). I paid for all those extra
  parameters and got almost nothing back.
- **Adding more data helped a lot.** The *same* 10.7M model on 1 MB bottomed out
  at 1.475 and then overfit catastrophically (val climbed to 1.92 while the model
  memorized the corpus). On 5.6 MB it reached 1.364, was still improving at the
  end of the run, and never overfit at all. Five times the data didn't give a
  small gain — it moved the model out of the overfitting regime entirely.

So it is **not** the case that "bigger model and more data both underwhelmed."
That flattens the whole point. The truth is the two levers did opposite things:
**more parameters did almost nothing, more data changed the regime.** My model
was starved of data, not of capacity, and the experiment made that impossible to
miss — the bigger model couldn't stretch its legs because there wasn't enough
text to fill it.

## One corner I haven't filled in yet (Run C)

Full honesty: the 2×2 isn't actually complete. I ran three of its four cells —
10.7M on 1 MB, 10.7M on 5.6 MB, and 19M on 5.6 MB. The missing corner is **Run C:
19M params on the 1 MB corpus**, and I haven't executed it yet. It's the control
that closes the square, and its job is specific — it should overfit *even harder*
than the 10.7M model did on 1 MB, because it puts even more capacity against the
same tiny dataset. If it overfits worse (an earlier val minimum, a bigger
train–val gap than the 1.55 the 10.7M hit), that confirms the strongest version
of the story: on scarce data, adding parameters isn't just wasteful, it's
actively harmful. I plan to run it and fill this in — until then, that corner of
the argument rests on the other three cells and the theory, not on a measurement.

## How this lines up with Kaplan

When I read Kaplan afterwards, the combined N-and-D equation (eq 1.5 in the
paper) turned out to be a precise description of what I'd seen. That equation
says the loss is set by whichever of two "bottleneck" terms is larger — the one
for model size, or the one for dataset size. My model was firmly in the
data-bottlenecked corner, so the data term dominated: adding parameters just made
the overfitting penalty worse and barely moved the loss, while adding data
attacked the thing that was actually holding me back. The paper's rule that data
has to scale *with* model size (D ∝ N^0.74) is exactly the coupling I'd felt when
the same parameter bump flipped from harmful on 1 MB to helpful on 5.6 MB.

One honesty note, so I don't overclaim the connection: Kaplan's *famous*
conclusion actually points the other way — "spend your compute on making the
model bigger." What I reproduced is closer to the **Chinchilla** correction (you
were all undertraining on data), which is why my experiment log calls it
"Chinchilla by hand." At my scale I was ~68× under the data a 19M model would
want. So the accurate way to put it is: my experiment confirmed the *mechanism*
Kaplan wrote down in eq 1.5, and it foreshadowed the *correction* Chinchilla
later made to Kaplan's headline advice. Reading the two papers as an argument is
much more alive to me now because I've already stood on the ground they're
arguing about.

## The meta-lesson (the reason I'm writing this down)

The order mattered. If I'd read the scaling laws first, I would have "known" that
big models on small data overfit — as a fact, the way you know a thing from a
textbook. Because I ran into it first — watched validation loss climb for 7,750
iterations while the model quietly memorized Shakespeare — I *understood* it, and
then the equations just gave names and exponents to a shape I'd already seen.

Experiment first, read second turned the paper from information into
confirmation. That's a way of learning I want to keep doing: get my hands dirty
enough to have real questions and a felt intuition, then let the literature
sharpen and formalize it. The math sticks far better when it's explaining
something you already couldn't un-see.
