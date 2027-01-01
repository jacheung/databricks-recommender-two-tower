"""Spike S4 model (MLflow models from code): query vector in, top 10 product ids from AI Search out."""

import mlflow
import pandas as pd
from databricks.vector_search.client import VectorSearchClient
from mlflow.pyfunc import PythonModel


class AISearchTopK(PythonModel):
    def load_context(self, context):
        config = context.model_config
        # No credentials passed: inside the endpoint they come from the index declared as a model resource.
        client = VectorSearchClient(disable_notice=True)
        self.index = client.get_index(endpoint_name=config["vs_endpoint"], index_name=config["index"])
        self.k = int(config["k"])

    def predict(self, context, model_input: pd.DataFrame) -> pd.DataFrame:
        top = []
        for vector in model_input["query_vector"]:
            result = self.index.similarity_search(
                query_vector=[float(x) for x in vector], columns=["product_id"], num_results=self.k
            )
            top.append([row[0] for row in result["result"]["data_array"]])
        return pd.DataFrame({"product_ids": top})


mlflow.models.set_model(AISearchTopK())
