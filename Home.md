# Development Guide

## Environment

`tmol` depends multiple external libraries, notably [pytorch](https://pytorch.org/) and the [pydata](http://pydata.org) software stack, and utilizes [conda](https://conda.io/docs/) to manage installation of these dependencies. 

A development and test environment can be bootstrapped via the [dev_setup](https://github.com/uw-ipd/tmol/blob/master/dev_setup) script. This script _requires_ a functional `conda` installation and, by default,
initializes a conda environment named `tmol`. It is _recommended_ that you
use [`direnv`](https://direnv.net) to ensure that the `tmol` environment
is activated.

## Development Workflow

*Before diving in below, remember that this workflow is only mandatory for `master`. Development branches can, and should, be organized with your [personal best practices](http://sethrobertson.github.io/GitBestPractices/).*

The primary goal of our shared development workflow is to maintain a stable, high quality `master` branch. To aid in this, potentially Sisyphean, task we utilize a set of simple, inviolable, core principles:

### Pull-request Flow

All changes to master should be performed via [pull request flow](https://guides.github.com/introduction/flow/), with a PR serving as a core point of development, discussion, testing and review. We close pull requests via [squash or rebase](https://help.github.com/articles/about-pull-request-merges/), so that master contains a tidy, linear project history.

A pull request should land as an "atomic" unit of work, representing a single set of related changes. A larger feature may span multiple pull requests, however each pull request should stand alone. If a request appears to be growing "too large" to review, utilize a [stacked pull](https://graysonkoonce.com/stacked-pull-requests-keeping-github-diffs-small/) to partition the work.

### Automated Testing

We maintain an automated test suite executed via [buildkite](https://buildkite.com/uw-ipd/tmol). The test suite *must* always be passing for `master`, and is available for *any* open branch via pull request.

### Code Review

Review resources:

* [Code reviews are worth their weight in gold.](https://chromatichq.com/blog/code-reviews-are-worth-their-weight-gold)
* [How about code review?](https://slack.engineering/how-about-code-reviews-2695fb10d034)
* [On empathy & pull requests.](https://slack.engineering/on-empathy-pull-requests-979e4257d158/)
* [[My] code sucks...](https://jml.io/pages/your-code-sucks-and-i-hate-you.html)

### Documentation

* [How to write good test docstrings.](https://jml.io/pages/test-docstrings.html)