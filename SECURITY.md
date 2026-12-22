# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub instead: on the repository's **Security** tab, choose
**Report a vulnerability**
([direct link](https://github.com/labofbabel/utomata/security/advisories/new)).

Include what you found, how to reproduce it, and the utomata version. You will
get an answer as soon as possible; utomata is maintained by one person, so
please allow a few days.

## Supported versions

utomata is in beta. Fixes go into the latest release only.

## Scope

utomata runs sketches as WebGPU compute and render work in the page or runtime
that hosts it. Reports are especially welcome about:

- a sketch or capsule that can do more than compute on the GPU (for example run
  JavaScript, read other data from the page, or make network requests);
- crashes or hangs of the browser or GPU process caused by a sketch.

A sketch that is simply slow, or uses a lot of GPU memory, is a bug rather than
a vulnerability: please open a regular issue.
