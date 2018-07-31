## "Object Functional Style"

Use an "object functional" style when possible.

To begin grokking see:

1. ["Boundaries", Gary Bernhardt](https://www.destroyallsoftware.com/talks/boundaries):
  Program organization as a functional core and imperative shell, connected by simple object interfaces.
1. ["Enemy of the State", Justin Spahr-Summers](https://speakerdeck.com/jspahrsummers/enemy-of-the-state):
  Representation of data types as "frozen"/"functional" objects.
1. ["Functional Core, Imperative Shell", @kbilsted](https://gist.github.com/kbilsted/abdc017858cad68c3e7926b03646554e):
  Collection of references the functional-object paradigm.

## Data Classes

Use of [attrs-based](http://www.attrs.org/en/stable/overview.html) data classes as primary data types.

Data classes should be preferred over dicts, tuples and other forms of class definition whenever possible.

Data classes should be cohesive and be oriented around a [single responsibility](http://rcardin.github.io/solid/srp/programming/2017/12/31/srp-done-right.html).
...but an objects responsibility may be to contain two independent objects.


## Factory Functions

[Factory functions](https://en.wikipedia.org/wiki/Factory_(object-oriented_programming)) should be preferred over the use of complex constructors, abstracting class [initialization](http://www.attrs.org/en/stable/init.html) from the attrs-based `__init__`.

Factory functions from primitive (ie. dicts, tensors, ...) or lower-level types should be defined as a dataclass `@classmethod`. 

## Mixins

[Mixin classes](https://en.wikipedia.org/wiki/Mixin) should be used, when possible, to abstract and isolate object behavior.
