using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Microsoft.ML.OnnxRuntime;                // для InferenceSession
using Microsoft.ML.OnnxRuntime.Tensors;        // для создания Tensor<float>
using SixLabors.ImageSharp;                    // для работы с Image
using SixLabors.ImageSharp.PixelFormats;       // для Rgb24
using SixLabors.ImageSharp.Processing;         // для Resize, Crop

public class EmbeddingModel
{
    public int ImgWidth { get; set; }
    public int ImgHeight { get; set; }
    public int EmbeddingShape { get; set; }
    public int BatchSize { get; set; }
    public InferenceSession inferenceSession { get; set; }

    public EmbeddingModel(int imgWidth, int imgHeight, int embeddingShape, int batchSize, string modelPath)
    {
        ImgWidth = imgWidth;
        ImgHeight = imgHeight;
        EmbeddingShape = embeddingShape;
        BatchSize = batchSize;

        inferenceSession = new InferenceSession(modelPath);
    }

    // Виртуальный метод препроцессинга (переопределяется в дочерних классах)
    public virtual List<NamedOnnxValue> Preprocessing(List<Image<Rgb24>> inputImages)
    {
        throw new NotImplementedException("Метод должен быть переопределен в дочернем классе");
    }

    // Получение эмбеддингов из тензора
    public float[][] GetEmbeddings(List<NamedOnnxValue> inputTensor)
    {
        using var results = this.inferenceSession.Run(inputTensor);
        var output = results.First().AsTensor<float>();

        // Конвертируем тензор в массив эмбеддингов
        int batchSize = output.Dimensions[0];
        int embeddingSize = output.Dimensions[1];

        var embeddings = new float[batchSize][];
        for (int i = 0; i < batchSize; i++)
        {
            embeddings[i] = new float[embeddingSize];
            for (int j = 0; j < embeddingSize; j++)
            {
                embeddings[i][j] = output[i, j];
            }
        }

        return embeddings;
    }

    // Основной метод обработки всех изображений
    public List<float[]> ProcessAllImages(string imagesDir)
    {
        var imageManager = new ImageManager(this.BatchSize, imagesDir);
        var allImages = imageManager.LoadImages();

        Console.WriteLine($"Загружено {allImages.Count} изображений");

        var allEmbeddings = new List<float[]>();
        var batches = imageManager.CreateBatches(allImages);

        Console.WriteLine($"Создано {batches.Count} батчей");

        int batchNum = 0;
        foreach (var batch in batches)
        {
            Console.WriteLine($"Обработка батча {batchNum + 1}/{batches.Count}...");

            // Препроцессинг
            var inputTensor = this.Preprocessing(batch);

            // Инференс
            var batchEmbeddings = this.GetEmbeddings(inputTensor);

            // Добавляем эмбеддинги в общий список
            allEmbeddings.AddRange(batchEmbeddings);

            // Освобождаем ресурсы изображений в батче
            foreach (var img in batch)
            {
                img?.Dispose();
            }

            batchNum++;
        }

        Console.WriteLine($"Получено {allEmbeddings.Count} эмбеддингов");
        return allEmbeddings;
    }

    // Нормализация эмбеддингов (для косинусного сходства в кластеризации)
    public static List<float[]> NormalizeEmbeddings(List<float[]> embeddings)
    {
        var normalized = new List<float[]>();

        foreach (var emb in embeddings)
        {
            float norm = 0;
            for (int i = 0; i < emb.Length; i++)
            {
                norm += emb[i] * emb[i];
            }
            norm = (float)Math.Sqrt(norm);

            var normalizedEmb = new float[emb.Length];
            for (int i = 0; i < emb.Length; i++)
            {
                normalizedEmb[i] = emb[i] / norm;
            }
            normalized.Add(normalizedEmb);
        }

        return normalized;
    }
}

public class ResNet50 : EmbeddingModel
{
    public ResNet50(string modelPath, int batchSize = 32)
        : base(224, 224, 2048, batchSize, modelPath)
    {
    }

    public override List<NamedOnnxValue> Preprocessing(List<Image<Rgb24>> inputImages)
    {
        int actualBatchSize = inputImages.Count;
        var dim = new int[] { actualBatchSize, 3, this.ImgHeight, this.ImgWidth };
        var inputTensor = new DenseTensor<float>(dim);

        int singleImageSize = 3 * this.ImgHeight * this.ImgWidth;

        // ImageNet нормализация
        float[] mean = { 0.485f, 0.456f, 0.406f };
        float[] std = { 0.229f, 0.224f, 0.225f };

        for (int i = 0; i < actualBatchSize; i++)
        {
            var im = inputImages[i];

            // Resize и Crop
            im.Mutate(x => x
                .Resize(new ResizeOptions
                {
                    Size = new Size(256, 256),
                    Mode = ResizeMode.Crop
                })
                .Crop(new Rectangle(16, 16, this.ImgWidth, this.ImgHeight))
            );

            // Заполняем тензор с нормализацией
            im.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < this.ImgHeight; y++)
                {
                    Span<Rgb24> pixelRow = accessor.GetRowSpan(y);
                    for (int x = 0; x < this.ImgWidth; x++)
                    {
                        // Нормализация: (pixel/255 - mean) / std
                        inputTensor[i, 0, y, x] = (pixelRow[x].R / 255f - mean[0]) / std[0]; // R
                        inputTensor[i, 1, y, x] = (pixelRow[x].G / 255f - mean[1]) / std[1]; // G
                        inputTensor[i, 2, y, x] = (pixelRow[x].B / 255f - mean[2]) / std[2]; // B
                    }
                }
            });
        }

        var input = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        return input;
    }
}

public class SwinTransformer : EmbeddingModel
{
    public SwinTransformer(string modelPath, int batchSize = 32)
        : base(224, 224, 768, batchSize, modelPath)
    {
    }

    public override List<NamedOnnxValue> Preprocessing(List<Image<Rgb24>> inputImages)
    {
        int actualBatchSize = inputImages.Count;
        var dim = new int[] { actualBatchSize, 3, this.ImgHeight, this.ImgWidth };
        var inputTensor = new DenseTensor<float>(dim);

        // ImageNet нормализация (такая же, как для ResNet)
        float[] mean = { 0.485f, 0.456f, 0.406f };
        float[] std = { 0.229f, 0.224f, 0.225f };

        for (int i = 0; i < actualBatchSize; i++)
        {
            var im = inputImages[i];

            // Resize к нужному размеру
            im.Mutate(x => x.Resize(this.ImgWidth, this.ImgHeight));

            // Заполняем тензор с нормализацией
            im.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < this.ImgHeight; y++)
                {
                    Span<Rgb24> pixelRow = accessor.GetRowSpan(y);
                    for (int x = 0; x < this.ImgWidth; x++)
                    {
                        inputTensor[i, 0, y, x] = (pixelRow[x].R / 255f - mean[0]) / std[0];
                        inputTensor[i, 1, y, x] = (pixelRow[x].G / 255f - mean[1]) / std[1];
                        inputTensor[i, 2, y, x] = (pixelRow[x].B / 255f - mean[2]) / std[2];
                    }
                }
            });
        }

        var input = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        return input;
    }
}

public class ImageManager
{
    public int ImageNumber { get; set; } = 0;
    public int BatchSize { get; set; }
    private string ImagesDir { get; set; }

    public ImageManager(int inputBatchSize, string imagesDir)
    {
        this.BatchSize = inputBatchSize;
        this.ImagesDir = imagesDir;
    }

    // Загрузка всех изображений из директории
    public List<Image<Rgb24>> LoadImages()
    {
        var images = new List<Image<Rgb24>>();

        // Все картинки в папке
        var allFiles = Directory.GetFiles(this.ImagesDir, "*.*", SearchOption.TopDirectoryOnly);

        foreach (var file in allFiles)
        {
            var extension = Path.GetExtension(file).ToLower();
            if (extension == ".jpg" || extension == ".jpeg" || extension == ".png")
            {
                try
                {
                    var image = Image.Load<Rgb24>(file);
                    images.Add(image);
                    ImageNumber++;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Ошибка при загрузке {file}: {ex.Message}");
                }
            }
        }

        return images;
    }

    // Разбивка изображений на батчи
    public List<List<Image<Rgb24>>> CreateBatches(List<Image<Rgb24>> images)
    {
        var batches = new List<List<Image<Rgb24>>>();

        for (int i = 0; i < images.Count; i += this.BatchSize)
        {
            int remaining = Math.Min(this.BatchSize, images.Count - i);
            var batch = images.GetRange(i, remaining);
            batches.Add(batch);
        }

        return batches;
    }
}


public class PrincipleComponentAnalysis
{
    private float[][] components;
    private float[] mean;
    private float[] explainedVariance;
    private float[] explainedVarianceRatio; // Добавлено: процент объясненной дисперсии
    private int nComponents;
    private int originalDim;
    private float totalVariance; // Общая дисперсия данных

    public PrincipleComponentAnalysis(int nComponents)
    {
        this.nComponents = nComponents;
    }

    public void Fit(List<float[]> embeddings)
    {
        int nSamples = embeddings.Count;
        originalDim = embeddings[0].Length;

        // Ограничение на количество компонент
        int maxComponents = Math.Min(nSamples, originalDim);
        if (nComponents > maxComponents)
        {
            Console.WriteLine($"⚠ Предупреждение: запрошено {nComponents} компонент, но максимум возможно {maxComponents}");
            Console.WriteLine($"  (т.к. образцов {nSamples} < размерности {originalDim})");
            nComponents = Math.Min(nComponents, maxComponents - 1); // -1 для запаса
        }

        Console.WriteLine($"PCA: Обучение на {nSamples} эмбеддингах размерности {originalDim}");

        // 1. Вычисление среднего
        mean = new float[originalDim];
        for (int j = 0; j < originalDim; j++)
        {
            float sum = 0;
            for (int i = 0; i < nSamples; i++)
            {
                sum += embeddings[i][j];
            }
            mean[j] = sum / nSamples;
        }

        // 2. Центрирование данных
        var centeredData = new float[nSamples][];
        for (int i = 0; i < nSamples; i++)
        {
            centeredData[i] = new float[originalDim];
            for (int j = 0; j < originalDim; j++)
            {
                centeredData[i][j] = embeddings[i][j] - mean[j];
            }
        }

        // 2.5. Вычисление общей дисперсии
        totalVariance = 0;
        for (int i = 0; i < nSamples; i++)
        {
            for (int j = 0; j < originalDim; j++)
            {
                totalVariance += centeredData[i][j] * centeredData[i][j];
            }
        }
        totalVariance /= nSamples;
        Console.WriteLine($"Общая дисперсия данных: {totalVariance:F4}");

        // 3. Вычисление главных компонент
        components = new float[nComponents][];
        explainedVariance = new float[nComponents];
        explainedVarianceRatio = new float[nComponents];

        Console.WriteLine($"PCA: Вычисление {nComponents} главных компонент...");

        for (int k = 0; k < nComponents; k++)
        {
            var component = InitializeRandomVector(originalDim);

            // Увеличенное количество итераций для сходимости
            float prevVariance = 0;
            for (int iter = 0; iter < 200; iter++)
            {
                var newComponent = new float[originalDim];

                // Умножение на ковариационную матрицу через данные
                for (int i = 0; i < nSamples; i++)
                {
                    float dotProduct = DotProduct(centeredData[i], component);
                    for (int j = 0; j < originalDim; j++)
                    {
                        newComponent[j] += centeredData[i][j] * dotProduct / nSamples;
                    }
                }

                // Ортогонализация Грама-Шмидта относительно предыдущих компонент
                for (int prevK = 0; prevK < k; prevK++)
                {
                    float projection = DotProduct(newComponent, components[prevK]);
                    for (int j = 0; j < originalDim; j++)
                    {
                        newComponent[j] -= projection * components[prevK][j];
                    }
                }

                // Нормализация
                float norm = (float)Math.Sqrt(DotProduct(newComponent, newComponent));

                // Проверка на вырождение
                if (norm < 1e-10)
                {
                    Console.WriteLine($"  ⚠ Компонента {k + 1}: вырожденная (норма < 1e-10), остановка");
                    nComponents = k; // Обрезаем количество компонент
                    Array.Resize(ref components, k);
                    Array.Resize(ref explainedVariance, k);
                    Array.Resize(ref explainedVarianceRatio, k);
                    goto FitComplete;
                }

                for (int j = 0; j < originalDim; j++)
                {
                    component[j] = newComponent[j] / norm;
                }

                // Проверка сходимости
                float currentVariance = 0;
                for (int i = 0; i < nSamples; i++)
                {
                    float projection = DotProduct(centeredData[i], component);
                    currentVariance += projection * projection;
                }
                currentVariance /= nSamples;

                if (Math.Abs(currentVariance - prevVariance) < 1e-8)
                {
                    break; // Сошлось
                }
                prevVariance = currentVariance;
            }

            // Вычисление объясненной дисперсии
            float variance = 0;
            for (int i = 0; i < nSamples; i++)
            {
                float projection = DotProduct(centeredData[i], component);
                variance += projection * projection;
            }
            explainedVariance[k] = variance / nSamples;
            explainedVarianceRatio[k] = explainedVariance[k] / totalVariance * 100;

            components[k] = component;

            // Улучшенный вывод с процентами
            Console.WriteLine($"  PC{k + 1}: дисперсия = {explainedVariance[k]:F4} ({explainedVarianceRatio[k]:F2}%)");

            // Раннее завершение если дисперсия слишком мала
            if (explainedVariance[k] < 1e-6)
            {
                Console.WriteLine($"  ⚠ Дисперсия < 1e-6, остановка на {k + 1} компонентах");
                nComponents = k + 1;
                Array.Resize(ref components, nComponents);
                Array.Resize(ref explainedVariance, nComponents);
                Array.Resize(ref explainedVarianceRatio, nComponents);
                break;
            }
        }

    FitComplete:
        float cumulativeVariance = explainedVarianceRatio.Sum();
        Console.WriteLine($"PCA: Суммарно объяснено {cumulativeVariance:F2}% дисперсии");
    }

    public List<float[]> Transform(List<float[]> embeddings)
    {
        if (components == null || mean == null)
        {
            throw new InvalidOperationException("PCA не обучен! Сначала вызовите Fit()");
        }

        Console.WriteLine($"PCA: Трансформация {embeddings.Count} эмбеддингов: {originalDim} → {nComponents}");

        var transformed = new List<float[]>();

        foreach (var embedding in embeddings)
        {
            var reduced = new float[nComponents];

            var centered = new float[originalDim];
            for (int j = 0; j < originalDim; j++)
            {
                centered[j] = embedding[j] - mean[j];
            }

            for (int k = 0; k < nComponents; k++)
            {
                reduced[k] = DotProduct(centered, components[k]);
            }

            transformed.Add(reduced);
        }

        return transformed;
    }

    public List<float[]> FitTransform(List<float[]> embeddings)
    {
        Fit(embeddings);
        return Transform(embeddings);
    }

    private float[] InitializeRandomVector(int size)
    {
        var random = new Random(42); // Фиксированный seed для воспроизводимости
        var vector = new float[size];
        for (int i = 0; i < size; i++)
        {
            vector[i] = (float)(random.NextDouble() * 2 - 1);
        }
        return vector;
    }

    private float DotProduct(float[] a, float[] b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public void PrintInfo()
    {
        Console.WriteLine($"\n=== Информация о PCA ===");
        Console.WriteLine($"Исходная размерность: {originalDim}");
        Console.WriteLine($"Целевая размерность: {nComponents}");
        Console.WriteLine($"Общая дисперсия: {totalVariance:F4}");
        Console.WriteLine($"\nОбъясненная дисперсия по компонентам:");

        float cumulative = 0;
        for (int i = 0; i < Math.Min(20, nComponents); i++) // Показываем первые 20
        {
            cumulative += explainedVarianceRatio[i];
            Console.WriteLine($"  PC{i + 1}: {explainedVariance[i]:F4} ({explainedVarianceRatio[i]:F2}%) | накопленная: {cumulative:F2}%");
        }

        if (nComponents > 20)
        {
            Console.WriteLine($"  ... (показаны первые 20 из {nComponents})");
        }

        Console.WriteLine($"\nВсего объяснено: {explainedVarianceRatio.Sum():F2}% дисперсии");
    }
}

public abstract class ClusteringAlgorithm
{
    // Общие свойства для всех алгоритмов кластеризации
    protected List<float[]> data;               // Данные для кластеризации
    protected int[] labels;                     // Метки кластеров для каждой точки
    protected bool isFitted = false;            // Флаг обученности модели
    protected const int NOISE = -1;             // Метка для шума/выбросов
    protected const int UNDEFINED = -2;         // Временная метка (не обработано)

    public enum DistanceMetric
    {
        Euclidean,
        Cosine,
        Manhattan
    }
    public DistanceMetric Metric { get; set; }

    protected ClusteringAlgorithm(DistanceMetric metric = DistanceMetric.Euclidean)
    {
        this.Metric = metric;
    }

    public abstract int[] FitPredict(List<float[]> inputData);

    public abstract string GetAlgorithmName();


    public abstract string GetParametersInfo();


    public int[] GetLabels()
    {
        if (!isFitted)
        {
            throw new InvalidOperationException("Модель не обучена! Вызовите FitPredict() сначала.");
        }
        return labels;
    }


    public int GetNumberOfClusters()
    {
        if (!isFitted)
        {
            return 0;
        }
        return labels.Where(l => l >= 0).Distinct().Count();
    }


    public virtual int GetNoisePointsCount()
    {
        if (!isFitted)
        {
            return 0;
        }
        return labels.Count(l => l == NOISE);
    }


    public Dictionary<int, int> GetClusterSizes()
    {
        if (!isFitted)
        {
            return new Dictionary<int, int>();
        }

        var sizes = new Dictionary<int, int>();
        foreach (var label in labels)
        {
            if (sizes.ContainsKey(label))
            {
                sizes[label]++;
            }
            else
            {
                sizes[label] = 1;
            }
        }
        return sizes;
    }

    public float ComputeDistance(float[] point1, float[] point2)
    {
        switch (Metric)
        {
            case DistanceMetric.Euclidean:
                return EuclideanDistance(point1, point2);

            case DistanceMetric.Cosine:
                return CosineDistance(point1, point2);

            case DistanceMetric.Manhattan:
                return ManhattanDistance(point1, point2);

            default:
                throw new ArgumentException($"Неизвестная метрика: {Metric}");
        }
    }

    // Метрики расстояний
    private float EuclideanDistance(float[] a, float[] b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return (float)Math.Sqrt(sum);
    }

    private float CosineDistance(float[] a, float[] b)
    {
        float dotProduct = 0;
        float normA = 0;
        float normB = 0;

        for (int i = 0; i < a.Length; i++)
        {
            dotProduct += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }

        float cosineSimilarity = dotProduct / ((float)Math.Sqrt(normA) * (float)Math.Sqrt(normB));
        return 1 - cosineSimilarity;
    }

    private float ManhattanDistance(float[] a, float[] b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += Math.Abs(a[i] - b[i]);
        }
        return sum;
    }


    public virtual void PrintClusteringResults()
    {
        if (!isFitted)
        {
            Console.WriteLine("Модель не обучена");
            return;
        }

        Console.WriteLine($"\n=== Результаты кластеризации: {GetAlgorithmName()} ===");
        Console.WriteLine($"Найдено кластеров: {GetNumberOfClusters()}");

        int noiseCount = GetNoisePointsCount();
        if (noiseCount > 0)
        {
            Console.WriteLine($"Точек шума: {noiseCount}");
        }

        var clusterSizes = GetClusterSizes();
        Console.WriteLine("\nРаспределение по кластерам:");

        foreach (var kvp in clusterSizes.OrderBy(x => x.Key))
        {
            string clusterName = kvp.Key == NOISE ? "ШУМ" : $"Кластер {kvp.Key}";
            Console.WriteLine($"  {clusterName}: {kvp.Value} точек");
        }
    }


    public virtual void PrintDetailedInfo()
    {
        if (!isFitted)
        {
            Console.WriteLine("Модель не обучена");
            return;
        }

        Console.WriteLine($"\n=== Подробная информация: {GetAlgorithmName()} ===");
        Console.WriteLine($"Параметры:");
        Console.WriteLine($"  {GetParametersInfo()}");
        Console.WriteLine($"  - метрика расстояния: {Metric}");
        Console.WriteLine($"\nРезультаты:");
        Console.WriteLine($"  - Всего точек: {data.Count}");
        Console.WriteLine($"  - Размерность: {data[0].Length}");
        Console.WriteLine($"  - Кластеров: {GetNumberOfClusters()}");

        int noiseCount = GetNoisePointsCount();
        if (noiseCount > 0)
        {
            Console.WriteLine($"  - Шума: {noiseCount} ({(float)noiseCount / data.Count * 100:F2}%)");
        }

        var clusterSizes = GetClusterSizes().Where(kvp => kvp.Key >= 0).OrderByDescending(kvp => kvp.Value);
        if (clusterSizes.Any())
        {
            Console.WriteLine($"  - Самый большой кластер: {clusterSizes.First().Value} точек");
            Console.WriteLine($"  - Самый маленький кластер: {clusterSizes.Last().Value} точек");
            Console.WriteLine($"  - Средний размер кластера: {clusterSizes.Average(kvp => kvp.Value):F1} точек");
        }
    }


    public void SaveResults(string filename)
    {
        if (!isFitted)
        {
            throw new InvalidOperationException("Модель не обучена!");
        }

        try
        {
            using (var writer = new System.IO.StreamWriter(filename))
            {
                writer.WriteLine("PointIndex,ClusterLabel");
                for (int i = 0; i < labels.Length; i++)
                {
                    writer.WriteLine($"{i},{labels[i]}");
                }
            }
            Console.WriteLine($"✅ Результаты сохранены в {filename}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Ошибка при сохранении: {ex.Message}");
        }
    }
}

public class DBSCAN : ClusteringAlgorithm
{
    public float Eps { get; set; }
    public int MinSamples { get; set; }

    public DBSCAN(float eps = 0.5f, int minSamples = 5, DistanceMetric metric = DistanceMetric.Euclidean)
        : base(metric)
    {
        this.Eps = eps;
        this.MinSamples = minSamples;
    }

    public override string GetAlgorithmName()
    {
        return "DBSCAN";
    }

    public override string GetParametersInfo()
    {
        return $"eps={Eps}, minSamples={MinSamples}";
    }

    public override int[] FitPredict(List<float[]> inputData)
    {
        this.data = inputData;
        int n = data.Count;

        labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            labels[i] = UNDEFINED;
        }

        int currentCluster = 0;

        for (int i = 0; i < n; i++)
        {
            if (labels[i] != UNDEFINED)
            {
                continue;
            }

            var neighbors = GetNeighbors(i);

            if (neighbors.Count < MinSamples)
            {
                labels[i] = NOISE;
            }
            else
            {
                ExpandCluster(i, neighbors, currentCluster);
                currentCluster++;
            }
        }

        this.isFitted = true;
        return labels;
    }

    private List<int> GetNeighbors(int pointIdx)
    {
        var neighbors = new List<int>();

        for (int j = 0; j < data.Count; j++)
        {
            float distance = ComputeDistance(data[pointIdx], data[j]);

            if (distance <= Eps)
            {
                neighbors.Add(j);
            }
        }

        return neighbors;
    }

    private void ExpandCluster(int pointIdx, List<int> neighbors, int clusterLabel)
    {
        labels[pointIdx] = clusterLabel;

        var queue = new Queue<int>(neighbors);

        while (queue.Count > 0)
        {
            int currentPoint = queue.Dequeue();

            if (labels[currentPoint] == clusterLabel)
            {
                continue;
            }

            if (labels[currentPoint] == NOISE)
            {
                labels[currentPoint] = clusterLabel;
            }

            if (labels[currentPoint] != UNDEFINED)
            {
                continue;
            }

            labels[currentPoint] = clusterLabel;

            var currentNeighbors = GetNeighbors(currentPoint);
            if (currentNeighbors.Count >= MinSamples)
            {
                foreach (var neighbor in currentNeighbors)
                {
                    if (labels[neighbor] == UNDEFINED || labels[neighbor] == NOISE)
                    {
                        queue.Enqueue(neighbor);
                    }
                }
            }
        }
    }
}


public class KMeans : ClusteringAlgorithm
{
    public int NClusters { get; set; }
    public int MaxIterations { get; set; }
    public float Tolerance { get; set; }

    private float[][] centroids;
    private Random random;

    public KMeans(int nClusters = 3, int maxIterations = 300, float tolerance = 1e-4f,
                  DistanceMetric metric = DistanceMetric.Euclidean, int randomSeed = 42)
        : base(metric)
    {
        this.NClusters = nClusters;
        this.MaxIterations = maxIterations;
        this.Tolerance = tolerance;
        this.random = new Random(randomSeed);
    }

    public override string GetAlgorithmName()
    {
        return "K-Means";
    }

    public override string GetParametersInfo()
    {
        return $"n_clusters={NClusters}, max_iter={MaxIterations}";
    }

    public override int GetNoisePointsCount()
    {
        return 0;
    }

    public override int[] FitPredict(List<float[]> inputData)
    {
        this.data = inputData;
        int n = data.Count;
        int dim = data[0].Length;

        labels = new int[n];

        InitializeCentroids();

        for (int iter = 0; iter < MaxIterations; iter++)
        {
            AssignPointsToClusters();
            float shift = UpdateCentroids();

            if (shift < Tolerance)
            {
                break;
            }
        }

        this.isFitted = true;
        return labels;
    }

    private void InitializeCentroids()
    {
        int dim = data[0].Length;
        centroids = new float[NClusters][];

        var indices = Enumerable.Range(0, data.Count)
            .OrderBy(x => random.Next())
            .Take(NClusters)
            .ToArray();

        for (int i = 0; i < NClusters; i++)
        {
            centroids[i] = (float[])data[indices[i]].Clone();
        }
    }

    private void AssignPointsToClusters()
    {
        for (int i = 0; i < data.Count; i++)
        {
            float minDistance = float.MaxValue;
            int closestCluster = 0;

            for (int k = 0; k < NClusters; k++)
            {
                float distance = ComputeDistance(data[i], centroids[k]);
                if (distance < minDistance)
                {
                    minDistance = distance;
                    closestCluster = k;
                }
            }

            labels[i] = closestCluster;
        }
    }

    private float UpdateCentroids()
    {
        float totalShift = 0;
        int dim = data[0].Length;

        for (int k = 0; k < NClusters; k++)
        {
            var clusterPoints = new List<float[]>();
            for (int i = 0; i < data.Count; i++)
            {
                if (labels[i] == k)
                {
                    clusterPoints.Add(data[i]);
                }
            }

            if (clusterPoints.Count == 0)
            {
                continue;
            }

            var newCentroid = new float[dim];
            foreach (var point in clusterPoints)
            {
                for (int j = 0; j < dim; j++)
                {
                    newCentroid[j] += point[j];
                }
            }
            for (int j = 0; j < dim; j++)
            {
                newCentroid[j] /= clusterPoints.Count;
            }

            float shift = ComputeDistance(centroids[k], newCentroid);
            totalShift += shift;

            centroids[k] = newCentroid;
        }

        return totalShift;
    }

    public float[][] GetCentroids()
    {
        if (!isFitted)
        {
            throw new InvalidOperationException("Модель не обучена!");
        }
        return centroids;
    }
}


public class HierarchicalClustering : ClusteringAlgorithm
{
    public enum LinkageMethod
    {
        Single,
        Complete,
        Average
    }

    public int NClusters { get; set; }
    public LinkageMethod Linkage { get; set; }

    public HierarchicalClustering(int nClusters = 3, LinkageMethod linkage = LinkageMethod.Average,
                                   DistanceMetric metric = DistanceMetric.Euclidean)
        : base(metric)
    {
        this.NClusters = nClusters;
        this.Linkage = linkage;
    }

    public override string GetAlgorithmName()
    {
        return "Hierarchical";
    }

    public override string GetParametersInfo()
    {
        return $"n_clusters={NClusters}, linkage={Linkage}";
    }

    public override int GetNoisePointsCount()
    {
        return 0;
    }

    public override int[] FitPredict(List<float[]> inputData)
    {
        this.data = inputData;
        int n = data.Count;

        labels = new int[n];

        var clusters = new List<List<int>>();
        for (int i = 0; i < n; i++)
        {
            clusters.Add(new List<int> { i });
        }

        while (clusters.Count > NClusters)
        {
            float minDistance = float.MaxValue;
            int cluster1Idx = -1;
            int cluster2Idx = -1;

            for (int i = 0; i < clusters.Count; i++)
            {
                for (int j = i + 1; j < clusters.Count; j++)
                {
                    float distance = ComputeClusterDistance(clusters[i], clusters[j]);
                    if (distance < minDistance)
                    {
                        minDistance = distance;
                        cluster1Idx = i;
                        cluster2Idx = j;
                    }
                }
            }

            clusters[cluster1Idx].AddRange(clusters[cluster2Idx]);
            clusters.RemoveAt(cluster2Idx);
        }

        for (int k = 0; k < clusters.Count; k++)
        {
            foreach (int pointIdx in clusters[k])
            {
                labels[pointIdx] = k;
            }
        }

        this.isFitted = true;
        return labels;
    }

    private float ComputeClusterDistance(List<int> cluster1, List<int> cluster2)
    {
        switch (Linkage)
        {
            case LinkageMethod.Single:
                float minDist = float.MaxValue;
                foreach (int i in cluster1)
                {
                    foreach (int j in cluster2)
                    {
                        float dist = ComputeDistance(data[i], data[j]);
                        if (dist < minDist) minDist = dist;
                    }
                }
                return minDist;

            case LinkageMethod.Complete:
                float maxDist = float.MinValue;
                foreach (int i in cluster1)
                {
                    foreach (int j in cluster2)
                    {
                        float dist = ComputeDistance(data[i], data[j]);
                        if (dist > maxDist) maxDist = dist;
                    }
                }
                return maxDist;

            case LinkageMethod.Average:
                float sumDist = 0;
                int count = 0;
                foreach (int i in cluster1)
                {
                    foreach (int j in cluster2)
                    {
                        sumDist += ComputeDistance(data[i], data[j]);
                        count++;
                    }
                }
                return sumDist / count;

            default:
                throw new ArgumentException($"Неизвестный метод linkage: {Linkage}");
        }
    }
}



public static class ClusteringMetrics
{

    public static float ComputeSilhouetteScore(List<float[]> data, int[] labels,
                                                ClusteringAlgorithm algorithm)
    {
        int n = data.Count;
        float totalScore = 0;
        int validPoints = 0;

        var clusterIndices = new Dictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            int label = labels[i];
            if (label == -1) continue; // Пропускаем шум

            if (!clusterIndices.ContainsKey(label))
            {
                clusterIndices[label] = new List<int>();
            }
            clusterIndices[label].Add(i);
        }

        for (int i = 0; i < n; i++)
        {
            int label = labels[i];
            if (label == -1) continue;

            var currentCluster = clusterIndices[label];
            if (currentCluster.Count == 1) continue;

            // a(i) - среднее расстояние до точек своего кластера
            float a = 0;
            foreach (int j in currentCluster)
            {
                if (i != j)
                {
                    a += algorithm.ComputeDistance(data[i], data[j]);
                }
            }
            a /= (currentCluster.Count - 1);

            // b(i) - минимальное среднее расстояние до точек других кластеров
            float b = float.MaxValue;
            foreach (var kvp in clusterIndices)
            {
                if (kvp.Key == label) continue;

                float avgDist = 0;
                foreach (int j in kvp.Value)
                {
                    avgDist += algorithm.ComputeDistance(data[i], data[j]);
                }
                avgDist /= kvp.Value.Count;

                if (avgDist < b)
                {
                    b = avgDist;
                }
            }

            float s = (b - a) / Math.Max(a, b);
            totalScore += s;
            validPoints++;
        }

        return validPoints > 0 ? totalScore / validPoints : 0;
    }

    public static float ComputeDaviesBouldinIndex(List<float[]> data, int[] labels,
                                                   ClusteringAlgorithm algorithm)
    {
        var clusterIndices = new Dictionary<int, List<int>>();
        for (int i = 0; i < labels.Length; i++)
        {
            int label = labels[i];
            if (label == -1) continue;

            if (!clusterIndices.ContainsKey(label))
            {
                clusterIndices[label] = new List<int>();
            }
            clusterIndices[label].Add(i);
        }

        if (clusterIndices.Count <= 1) return 0;

        var centroids = new Dictionary<int, float[]>();
        foreach (var kvp in clusterIndices)
        {
            int dim = data[0].Length;
            var centroid = new float[dim];
            foreach (int idx in kvp.Value)
            {
                for (int j = 0; j < dim; j++)
                {
                    centroid[j] += data[idx][j];
                }
            }
            for (int j = 0; j < dim; j++)
            {
                centroid[j] /= kvp.Value.Count;
            }
            centroids[kvp.Key] = centroid;
        }

        // Вычислить внутрикластерные расстояния
        var clusterScatter = new Dictionary<int, float>();
        foreach (var kvp in clusterIndices)
        {
            float scatter = 0;
            foreach (int idx in kvp.Value)
            {
                scatter += algorithm.ComputeDistance(data[idx], centroids[kvp.Key]);
            }
            clusterScatter[kvp.Key] = scatter / kvp.Value.Count;
        }

        // Вычислить DB Index
        float dbIndex = 0;
        foreach (var i in clusterIndices.Keys)
        {
            float maxRatio = 0;
            foreach (var j in clusterIndices.Keys)
            {
                if (i == j) continue;

                float distCentroids = algorithm.ComputeDistance(centroids[i], centroids[j]);
                float ratio = (clusterScatter[i] + clusterScatter[j]) / distCentroids;

                if (ratio > maxRatio)
                {
                    maxRatio = ratio;
                }
            }
            dbIndex += maxRatio;
        }

        return dbIndex / clusterIndices.Count;
    }

    public static float ComputeCalinskiHarabaszScore(List<float[]> data, int[] labels,
                                                      ClusteringAlgorithm algorithm)
    {
        var clusterIndices = new Dictionary<int, List<int>>();
        for (int i = 0; i < labels.Length; i++)
        {
            int label = labels[i];
            if (label == -1) continue;

            if (!clusterIndices.ContainsKey(label))
            {
                clusterIndices[label] = new List<int>();
            }
            clusterIndices[label].Add(i);
        }

        int k = clusterIndices.Count;
        if (k <= 1) return 0;

        int n = clusterIndices.Values.Sum(list => list.Count);
        int dim = data[0].Length;

        // Общий центроид
        var overallCentroid = new float[dim];
        foreach (var kvp in clusterIndices)
        {
            foreach (int idx in kvp.Value)
            {
                for (int j = 0; j < dim; j++)
                {
                    overallCentroid[j] += data[idx][j];
                }
            }
        }
        for (int j = 0; j < dim; j++)
        {
            overallCentroid[j] /= n;
        }

        // Центроиды кластеров
        var centroids = new Dictionary<int, float[]>();
        foreach (var kvp in clusterIndices)
        {
            var centroid = new float[dim];
            foreach (int idx in kvp.Value)
            {
                for (int j = 0; j < dim; j++)
                {
                    centroid[j] += data[idx][j];
                }
            }
            for (int j = 0; j < dim; j++)
            {
                centroid[j] /= kvp.Value.Count;
            }
            centroids[kvp.Key] = centroid;
        }

        // Between-cluster dispersion
        float betweenDispersion = 0;
        foreach (var kvp in clusterIndices)
        {
            float dist = algorithm.ComputeDistance(centroids[kvp.Key], overallCentroid);
            betweenDispersion += kvp.Value.Count * dist * dist;
        }

        // Within-cluster dispersion
        float withinDispersion = 0;
        foreach (var kvp in clusterIndices)
        {
            foreach (int idx in kvp.Value)
            {
                float dist = algorithm.ComputeDistance(data[idx], centroids[kvp.Key]);
                withinDispersion += dist * dist;
            }
        }

        if (withinDispersion == 0) return 0;

        return (betweenDispersion / withinDispersion) * ((n - k) / (float)(k - 1));
    }
}


public static class ClusteringExporter
{

    public static void SaveClustersToDisk(string sourceDir, int[] labels, string outputDir)
    {
        // Создать основную папку
        if (!System.IO.Directory.Exists(outputDir))
        {
            System.IO.Directory.CreateDirectory(outputDir);
        }

        // Получить список файлов изображений
        var imageFiles = System.IO.Directory.GetFiles(sourceDir, "*.*", System.IO.SearchOption.TopDirectoryOnly)
            .Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                       f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) ||
                       f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
                       f.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f)
            .ToList();

        if (imageFiles.Count != labels.Length)
        {
            throw new ArgumentException($"Количество изображений ({imageFiles.Count}) не совпадает с количеством меток ({labels.Length})");
        }

        // Подсчитать статистику
        var clusterSizes = new Dictionary<int, int>();
        for (int i = 0; i < labels.Length; i++)
        {
            int label = labels[i];
            if (!clusterSizes.ContainsKey(label))
            {
                clusterSizes[label] = 0;
            }
            clusterSizes[label]++;
        }

        Console.WriteLine($"\n=== Сохранение кластеров в {outputDir} ===");

        // Копировать файлы по кластерам
        for (int i = 0; i < labels.Length; i++)
        {
            int label = labels[i];
            string clusterName = label == -1 ? "noise" : $"cluster_{label}";
            string clusterDir = System.IO.Path.Combine(outputDir, clusterName);

            if (!System.IO.Directory.Exists(clusterDir))
            {
                System.IO.Directory.CreateDirectory(clusterDir);
            }

            string sourceFile = imageFiles[i];
            string fileName = System.IO.Path.GetFileName(sourceFile);
            string destFile = System.IO.Path.Combine(clusterDir, fileName);

            System.IO.File.Copy(sourceFile, destFile, overwrite: true);
        }

        // Вывод статистики
        foreach (var kvp in clusterSizes.OrderBy(x => x.Key))
        {
            string clusterName = kvp.Key == -1 ? "noise" : $"cluster_{kvp.Key}";
            Console.WriteLine($"  {clusterName}: {kvp.Value} изображений");
        }

        Console.WriteLine($"✅ Сохранено в {outputDir}");
    }


    public static void GenerateReport(string outputPath, ClusteringAlgorithm clusterer,
                                      float silhouette, float daviesBouldin, float calinskiHarabasz)
    {
        using (var writer = new System.IO.StreamWriter(outputPath))
        {
            writer.WriteLine("=== Отчет о кластеризации ===");
            writer.WriteLine($"Дата: {DateTime.Now}");
            writer.WriteLine($"Алгоритм: {clusterer.GetAlgorithmName()}");
            writer.WriteLine($"Параметры: {clusterer.GetParametersInfo()}");
            writer.WriteLine($"Метрика расстояния: {clusterer.Metric}");
            writer.WriteLine();
            writer.WriteLine($"Всего точек: {clusterer.GetLabels().Length}");
            writer.WriteLine($"Кластеров: {clusterer.GetNumberOfClusters()}");

            int noise = clusterer.GetNoisePointsCount();
            if (noise > 0)
            {
                writer.WriteLine($"Шум: {noise} ({(float)noise / clusterer.GetLabels().Length * 100:F2}%)");
            }

            writer.WriteLine();
            writer.WriteLine("=== Метрики качества ===");
            writer.WriteLine($"Silhouette Score: {silhouette:F4} (чем выше, тем лучше, макс 1.0)");
            writer.WriteLine($"Davies-Bouldin Index: {daviesBouldin:F4} (чем меньше, тем лучше)");
            writer.WriteLine($"Calinski-Harabasz Score: {calinskiHarabasz:F2} (чем выше, тем лучше)");
            writer.WriteLine();
            writer.WriteLine("=== Распределение по кластерам ===");

            var clusterSizes = clusterer.GetClusterSizes();
            foreach (var kvp in clusterSizes.OrderBy(x => x.Key))
            {
                string clusterName = kvp.Key == -1 ? "Шум" : $"Кластер {kvp.Key}";
                writer.WriteLine($"{clusterName}: {kvp.Value} точек");
            }
        }

        Console.WriteLine($"✅ Отчет сохранен: {outputPath}");
    }
}


public class Program
{
    public static void Main(string[] args)
    {
        try
        {
            string modelPath = @"C:\Users\vlad\Downloads\resnet50_batch16.onnx";
            string imagesDir = @"C:\Users\vlad\Downloads\test_clustering";
            string outputDir = @"C:\Users\vlad\Downloads\clustering_results";
            int batchSize = 16;

            // ========== ПАРАМЕТРЫ ==========
            bool usePCA = true;              // Использовать ли PCA
            int pcaDimension = 100;          // Размерность после PCA
            bool normalizeAfterPCA = true;   // Нормализовать после PCA

            var model = new ResNet50(modelPath, batchSize);

            // Получение эмбеддингов
            Console.WriteLine("=== Получение эмбеддингов ===");
            var embeddings = model.ProcessAllImages(imagesDir);
            Console.WriteLine($"Получено: {embeddings.Count} эмбеддингов, размерность: {embeddings[0].Length}\n");

            // PCA (опционально)
            List<float[]> processedEmbeddings;

            if (usePCA)
            {
                Console.WriteLine("=== PCA ===");
                var pca = new PrincipleComponentAnalysis(pcaDimension);
                processedEmbeddings = pca.FitTransform(embeddings);
                Console.WriteLine($"Размерность после PCA: {processedEmbeddings[0].Length}\n");
            }
            else
            {
                Console.WriteLine("=== PCA пропущено ===\n");
                processedEmbeddings = embeddings;
            }

            // Нормализация (опционально)
            List<float[]> finalEmbeddings;

            if (normalizeAfterPCA)
            {
                Console.WriteLine("=== Нормализация ===");
                finalEmbeddings = EmbeddingModel.NormalizeEmbeddings(processedEmbeddings);
                Console.WriteLine("Эмбеддинги нормализованы\n");
            }
            else
            {
                Console.WriteLine("=== Нормализация пропущена ===\n");
                finalEmbeddings = processedEmbeddings;
            }

            // Кластеризация
            Console.WriteLine("=== Кластеризация ===");

            // Выберите алгоритм (раскомментируйте нужный)
            //ClusteringAlgorithm clusterer = new DBSCAN(
            //    eps: 0.3f,
            //    minSamples: 5,
            //    metric: ClusteringAlgorithm.DistanceMetric.Cosine
            //);

            /*
            ClusteringAlgorithm clusterer = new KMeans(
                nClusters: 5,
                metric: ClusteringAlgorithm.DistanceMetric.Euclidean
            );
            */


            ClusteringAlgorithm clusterer = new HierarchicalClustering(
                nClusters: 5,
                linkage: HierarchicalClustering.LinkageMethod.Average,
                metric: ClusteringAlgorithm.DistanceMetric.Euclidean
            );


            Console.WriteLine($"Алгоритм: {clusterer.GetAlgorithmName()}");
            Console.WriteLine($"Размерность данных: {finalEmbeddings[0].Length}");

            var clusterLabels = clusterer.FitPredict(finalEmbeddings);
            clusterer.PrintClusteringResults();

            // Вычисление метрик
            Console.WriteLine("\n=== Метрики качества ===");
            float silhouette = ClusteringMetrics.ComputeSilhouetteScore(finalEmbeddings, clusterLabels, clusterer);
            float daviesBouldin = ClusteringMetrics.ComputeDaviesBouldinIndex(finalEmbeddings, clusterLabels, clusterer);
            float calinskiHarabasz = ClusteringMetrics.ComputeCalinskiHarabaszScore(finalEmbeddings, clusterLabels, clusterer);

            Console.WriteLine($"Silhouette Score: {silhouette:F4}");
            Console.WriteLine($"Davies-Bouldin Index: {daviesBouldin:F4}");
            Console.WriteLine($"Calinski-Harabasz Score: {calinskiHarabasz:F2}");

            // Сохранение результатов
            Console.WriteLine();
            ClusteringExporter.SaveClustersToDisk(imagesDir, clusterLabels, outputDir);

            // Генерация отчета
            string reportPath = System.IO.Path.Combine(outputDir, "clustering_report.txt");
            ClusteringExporter.GenerateReport(reportPath, clusterer, silhouette, daviesBouldin, calinskiHarabasz);

            // Итоговая информация
            Console.WriteLine($"\n=== Итого ===");
            Console.WriteLine($"PCA: {(usePCA ? $"Да ({pcaDimension}D)" : "Нет")}");
            Console.WriteLine($"Нормализация: {(normalizeAfterPCA ? "Да" : "Нет")}");
            Console.WriteLine($"Размерность: {embeddings[0].Length} → {finalEmbeddings[0].Length}");
            Console.WriteLine($"Кластеров: {clusterer.GetNumberOfClusters()}");
            Console.WriteLine($"✅ Готово!");

        }
        catch (Exception ex)
        {
            Console.WriteLine($"Ошибка: {ex.Message}");
            Console.WriteLine(ex.StackTrace);
        }
    }
}