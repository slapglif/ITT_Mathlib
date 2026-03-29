import Lake
open Lake DSL
package ITTMathlib where
  leanOptions := #[⟨`pp.unicode.fun, true⟩]
require mathlib from git "https://github.com/leanprover-community/mathlib4.git" @ "v4.29.0-rc8"
@[default_target]
lean_lib ITTMathlib where
  globs := #[.submodules `ITTMathlib]
