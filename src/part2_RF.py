import time
import warnings

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

warnings.filterwarnings("ignore")


def create_spark():
    
    spark = (SparkSession.builder
             .appName("StellarClassificationRF")
             .config("spark.eventLog.enabled", "true")
             .config("spark.eventLog.dir", "file:/opt/spark/events")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
               
def load_data(spark):
                         
    base = "file:///opt/spark/work-dir/data/"

    p1 = spark.read.csv(f"{base}master", header=True, inferSchema=True)
    p2 = spark.read.csv(f"{base}worker1", header=True, inferSchema=True)
    p3 = spark.read.csv(f"{base}worker2", header=True, inferSchema=True)

    return p1.unionByName(p2).unionByName(p3)


def preprocess(dataset, spark):                                
    df = dataset
    df.createOrReplaceTempView("data")

    # -9999 values in u, g and z that are placeholders for bad measurements
    df_filtered = spark.sql(f"""
        SELECT u, g, r, i, z, redshift, class,
        u - g AS u_g, g - r AS g_r, r - i AS r_i, i - z AS i_z  
        FROM data
        WHERE u > -100 AND g > -100 AND z > -100""")  # noqa: F541

    df_filtered = StringIndexer(
        inputCol='class',
        outputCol='type',
        handleInvalid='keep').fit(df_filtered).transform(df_filtered)

    required_feature = ['u', 'g', 'r', 'i', 'z', 'redshift',
                        'u_g', 'g_r', 'r_i', 'i_z']

    assembler = VectorAssembler(inputCols=required_feature, outputCol='features')

    train_df = None
    test_df = None

    for label in [0.0, 1.0, 2.0]:
        one_class = (df_filtered
                     .filter(df_filtered['type'] == label)
                     .orderBy(*required_feature)
                     .cache())
        one_class.count()

        train, test = one_class.randomSplit([0.8, 0.2], seed=42)

        train_df = train if train_df is None else train_df.unionByName(train)
        test_df = test if test_df is None else test_df.unionByName(test)

    train_df = assembler.transform(train_df.drop('class')).repartition(6).cache()
    test_df = assembler.transform(test_df.drop('class')).repartition(6).cache()

    return train_df, test_df


def random_forest_classifier(train, test, numTrees=20, maxDepth=5):

    rf = RandomForestClassifier(labelCol="type", featuresCol="features", seed=42, numTrees=numTrees, maxDepth=maxDepth)

    # keep training time 
    start = time.time()
    model = rf.fit(train)
    train_time = time.time() - start

    preds = model.transform(test)

    # evaluation metrics
    metrics = {}
    for metric in ["accuracy", "f1"]:
        evaluator = MulticlassClassificationEvaluator(labelCol="type", predictionCol="prediction", metricName=metric)
        metrics[metric] = evaluator.evaluate(preds)

    name = "Random Forest (Unified)"
    result = {"model": name, "accuracy": metrics["accuracy"], "f1": metrics["f1"], "train_time": train_time}

    print(f"\n{'Model':<25}{'Accuracy':>10}{'F1':>10}{'Train (s)':>12}")
    print(f"{result['model']:<25}{result['accuracy']:>10.4f}{result['f1']:>10.4f}{result['train_time']:>12.1f}")

    # confusion matrix 
    preds.groupBy("type").pivot("prediction").count().orderBy("type").fillna(0).show() # rows = true class, columns = predicted class

    return model, preds, result

def main(): 
    spark = create_spark()
    df = load_data(spark)
    train_df, test_df = preprocess(df, spark)
    random_forest_classifier(train_df, test_df, numTrees=100, maxDepth=15)

    spark.stop()
    
if __name__ == "__main__":
    main()