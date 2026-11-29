import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from pyspark.sql import SparkSession

from pipeline import mlp_classifier, preprocess, random_forest_classifier

NODES = ["master", "worker1", "worker2"]
prep_lock = Lock()

spark = (SparkSession.builder
         .appName("Node-jobs-simultaneous")
         .config("spark.scheduler.mode", "FAIR")
         .config("spark.eventLog.enabled", "true")
         .config("spark.eventLog.dir", "file:/opt/spark/events")
         .getOrCreate())
sc = spark.sparkContext
sc.setLogLevel("ERROR")


def run_node(node):
    # set the Spark scheduler pool and job description for this thread
    sc.setLocalProperty("spark.scheduler.pool", node)
    sc.setJobDescription(f"Node-{node}")

    start = time.time()
    df = spark.read.csv(f"file:///opt/spark/work-dir/data/{node}",
                        header=True, inferSchema=True)

    # preprocess() uses a temp view called "data", so run it one thread at a time
    with prep_lock:
        train_df, test_df = preprocess(df, spark)

    print(f"\n NODE: {node} | Train rows: {train_df.count()} | Test rows: {test_df.count()} | Total rows: {train_df.count() + test_df.count()} | Time: {time.time() - start:.1f} s  ")
    df.groupBy("class").count().show()
    _, _, rf = random_forest_classifier(train_df, test_df, numTrees=100, maxDepth=15)
    n_classes = train_df.union(test_df).select("type").distinct().count()
    _, _, mlp = mlp_classifier(train_df, test_df, layers=[10, 64, 32, n_classes], maxIter=200)

    return node, rf, mlp, time.time() - start


start = time.time()
with ThreadPoolExecutor(max_workers=3) as pool:      # three jobs at once
    results = list(pool.map(run_node, NODES))

print(f"\nAll three jobs finished in {time.time() - start:.1f} s")
for node, rf, mlp, t in results:
    print(f"{node:<8} RF acc={rf['accuracy']:.4f}  MLP acc={mlp['accuracy']:.4f}  time={t:.1f}s")

spark.stop()