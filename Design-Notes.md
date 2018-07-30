## Data Classes

Make extensive use of [attrs-based](http://www.attrs.org/en/stable/overview.html) data classes as primary data types. Data classes should, whenever possible, be ["object functional"](https://www.destroyallsoftware.com/talks/boundaries).

## Factory Functions

[Factory functions](https://en.wikipedia.org/wiki/Factory_(object-oriented_programming)) should be preferred over the use of complex constructors, abstracting class [initialization](http://www.attrs.org/en/stable/init.html) from the attrs-based `__init__`. Factory functions from primitive (ie. dicts, tensors, ...) or lower-level types should be defined as a dataclass `@classmethod`. 

## Mixins

[Mixin classes](https://en.wikipedia.org/wiki/Mixin) should be used, when possible, to abstract and isolate object behavior.