# Sources

- Ziwei Yang and Takeyuki Tamura, [HGPRGDel](https://github.com/MetNetComp/HGPRGDel). The implementation and illustration are based on [source revision b1386c2](https://github.com/MetNetComp/HGPRGDel/tree/b1386c298e497c07475b38eb0a7fafab4eddbbb1). The three checkpoints were trained again using the project’s reference data. The packaged models contain the learned prediction layers, network indices and pooled molecular features.
- The original project credits [MetNetComp](https://www.genome.jp/metnetcomp/database1/indexFiles/index.html) for its reference strategies and [BiGG Models](http://bigg.ucsd.edu/) and [MetaNetX/MNXref](https://www.metanetx.org/) for metabolite structures (CC BY 4.0). The structures were encoded into molecular features.
- Frozen molecular encoders used for feature extraction are [ESM-2](https://huggingface.co/facebook/esm2_t6_8M_UR50D) and [ChemBERTa](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM). Their weights are retrieved separately for custom training.

Third-party materials retain their source terms.
