using System;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HoaxDetectionApp
{
    // Data input class
    public class NewsData
    {
        [LoadColumn(0)]
        public string Label { get; set; }

        [LoadColumn(1)]
        public string Text { get; set; }
    }

    // Prediction output class
    public class NewsPrediction
    {
        // Predicted label (as string after mapping back)
        [ColumnName("PredictedLabel")]
        public string PredictedLabel { get; set; }

        // Scores for each class
        public float[] Score { get; set; }
    }

    class Program
    {
        static readonly string DataPath = Path.Combine(Environment.CurrentDirectory, "Data", "news_dataset.csv");
        static readonly string ModelPath = Path.Combine(Environment.CurrentDirectory, "MLModel", "newsModel.zip");

        static void Main(string[] args)
        {
            MLContext mlContext = new MLContext(seed: 0);

            // 1. Load data
            IDataView dataView = mlContext.Data.LoadFromTextFile<NewsData>(
                path: DataPath,
                hasHeader: true,
                separatorChar: ',');

                // 🔍 Tambahan: preview isi data untuk memastikan terbaca dengan benar
            var preview = mlContext.Data.CreateEnumerable<NewsData>(dataView, reuseRowObject: false);
            int count = 0;
            Console.WriteLine("Preview of loaded data:");
            foreach (var row in preview)
            {
                Console.WriteLine($"{row.Label} - {row.Text}");
                count++;
                if (count >= 5) break;
            }
            Console.WriteLine("-------------------------------------------");


            // 2. Split train/test
            var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 1);
            var trainData = split.TrainSet;
            var testData = split.TestSet;

            // 3. Define pipeline
            var pipeline = mlContext.Transforms.Conversion.MapValueToKey(outputColumnName: "LabelKey", inputColumnName: nameof(NewsData.Label))
                .Append(mlContext.Transforms.Text.FeaturizeText(outputColumnName: "Features", inputColumnName: nameof(NewsData.Text)))
                .Append(mlContext.Transforms.NormalizeMinMax("Features", "Features"))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                    labelColumnName: "LabelKey",
                    featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            // 4. Train model
            Console.WriteLine("Training the model...");
            var trainedModel = pipeline.Fit(trainData);
            Console.WriteLine("Training complete.");

            // 5. Evaluate
            Console.WriteLine("Evaluating the model on test data...");
            var predictions = trainedModel.Transform(testData);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "LabelKey", predictedLabelColumnName: "PredictedLabel");

            Console.WriteLine($"MicroAccuracy : {metrics.MicroAccuracy:F4}");
            Console.WriteLine($"MacroAccuracy : {metrics.MacroAccuracy:F4}");
            Console.WriteLine($"LogLoss       : {metrics.LogLoss:F4}");
            Console.WriteLine($"LogLossReduction : {metrics.LogLossReduction:F4}");

            // 6. Save model
            Directory.CreateDirectory(Path.GetDirectoryName(ModelPath));
            mlContext.Model.Save(trainedModel, trainData.Schema, ModelPath);
            Console.WriteLine($"Saved model to: {ModelPath}");

            // 7. Sample single prediction
            var predEngine = mlContext.Model.CreatePredictionEngine<NewsData, NewsPrediction>(trainedModel);

            var sample = new NewsData { Text = "Bantuan sembako gratis untuk semua keluarga, kirimkan nomor KTP untuk klaim" };
            var result = predEngine.Predict(sample);
            Console.WriteLine($"Text: {sample.Text}");
            Console.WriteLine($"Predicted label: {result.PredictedLabel}");

if (result.Score != null && result.Score.Length > 0)
{
    Console.WriteLine("Confidence scores per class:");
    for (int i = 0; i < result.Score.Length; i++)
    {
        Console.WriteLine($"  Class {i + 1}: {result.Score[i]:F4}");
    }
}
else
{
    Console.WriteLine("No scores returned. Model may need more training data.");
}
 
        }
    }
}
