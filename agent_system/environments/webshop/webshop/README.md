# WebShop text environment

Use Java 11 for the Lucene index and `curl` to download the catalog. Run these commands from the MAGE repository root.

```bash
python -m pip install -r agent_system/environments/webshop/webshop/requirements.txt
python -m spacy download en_core_web_sm
bash agent_system/environments/webshop/webshop/setup.sh -d small
bash examples/webshop/mage.sh
```

For the full catalog, run setup with `-d all` and append `env.webshop.use_small=False` to the launcher command. [WebShop](https://github.com/princeton-nlp/WebShop) · [Catalog mirror](https://huggingface.co/datasets/YWZBrandon/webshop-data)
