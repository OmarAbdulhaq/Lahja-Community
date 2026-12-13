# Third-party notices

Original Lahja software, documentation, canonical taxonomy definitions and software fixtures are prepared under the accompanying MIT licence. The taxonomy uses linguistic terms and operational label relationships. No external taxonomy payload, vendor tokenizer vocabulary, dataset text or trained weight is bundled. The optional tokenizer runtime reads tokenizer data from authorized external local artifacts.

| Component | Upstream licence information |
| --- | --- |
| NumPy, SciPy, scikit-learn, Joblib, PyTorch | BSD-family terms. Inspect the exact wheels for bundled-library licence and notice files. |
| Transformers, Tokenizers, Safetensors | Apache-2.0. Preserve upstream licence and applicable notices if redistributed. |
| ONNX Runtime and ONNX Runtime GPU | MIT with separate third-party notices accompanying runtime distributions. |
| PyYAML | MIT. Optional parsing of custom YAML definitions. |
| Hatchling and ONNX | Build or fixture-generation tools. Neither is bundled with the candidate. |

The candidate declares optional dependencies and leaves their installation to the package manager. Retain original notices when redistributing dependencies or building binary bundles. Model and dataset rights require source-specific review, including attribution, commercial use, hosting and distribution. Proprietary extensions can depend on the MIT library and retain required notices. Review exact redistributed files and the distribution channel before publication.
