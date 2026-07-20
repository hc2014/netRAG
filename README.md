# netRAG



**创建项目**：

vs2026创建一个控制台项目，框架选择.net 10。或者使用命令创建

```csharp
dotnet new console -n netRAG
cd netRAG
```



**安装依赖**：

```csharp
dotnet add package Microsoft.Extensions.AI.OpenAI --prerelease
dotnet add package Microsoft.SemanticKernel.Connectors.InMemory --prerelease
dotnet add package Microsoft.Extensions.Configuration.UserSecrets
```





**配置 API Key**

```csharp
dotnet user-secrets init
dotnet user-secrets set "OpenAI:ApiKey" 
```



**完整代码**：直接覆盖 `Program.cs`

```
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.VectorData;
using Microsoft.SemanticKernel.Connectors.InMemory;
using System.ClientModel;
using Microsoft.Extensions.Configuration;

// ================= 1. 基础设施配置 =================
var config = new ConfigurationBuilder().AddUserSecrets<Program>().Build();
var apiKey = config["OpenAI:ApiKey"] ?? throw new Exception("未配置 OpenAI:ApiKey");

var services = new ServiceCollection();
services.AddSingleton<IConfiguration>(config);

// 注册 Embedding 生成器 (使用 text-embedding-3-small，维度 1536)
services.AddSingleton<IEmbeddingGenerator<string, Embedding<float>>>(sp =>
{
    var client = new OpenAIClient(apiKey);
    return client.GetEmbeddingClient("text-embedding-3-small").AsEmbeddingGenerator();
});

// 注册内存向量库
services.AddSingleton<IVectorStore>(sp => new InMemoryVectorStore());

var provider = services.BuildServiceProvider();
var embeddingGen = provider.GetRequiredService<IEmbeddingGenerator<string, Embedding<float>>>();
var vectorStore = provider.GetRequiredService<IVectorStore>();

// ================= 2. 定义数据模型 =================
public class DocumentChunk
{
    [VectorStoreKey]
    public int Id { get; set; }

    [VectorStoreData]
    public string Content { get; set; } = string.Empty;

    [VectorStoreData]
    public string Source { get; set; } = string.Empty;

    [VectorStoreVector(1536, DistanceFunction.CosineSimilarity)]
    public ReadOnlyMemory<float> Vector { get; set; }
}

// ================= 3. 核心 RAG 管道 =================
async Task RunRagPipeline()
{
    var collection = vectorStore.GetCollection<int, DocumentChunk>("knowledge-base");
    await collection.CreateCollectionIfNotExistsAsync();

    // 3.1 模拟文档解析与分块 (实际项目可替换为 PdfPig/NPOI 读取文件)
    var rawTexts = new[]
    {
        "WPF 采用 MVVM 架构，通过数据绑定实现视图与逻辑分离。",
        "Milvus 是云原生向量数据库，支持 HNSW 和 IVF 索引。",
        "RAG 通过检索外部知识库来减少大模型幻觉。",
        ".NET 8 提供了 Microsoft.Extensions.AI 统一 AI 抽象层。",
        "C# 9 引入了 Record 类型，简化不可变数据模型。"
    };

    Console.WriteLine("📥 正在向量化文档...");
    var chunks = rawTexts.Select((text, i) => new DocumentChunk
    {
        Id = i,
        Content = text,
        Source = "internal-docs.txt"
    }).ToList();

    // 批量生成向量并写入
    foreach (var chunk in chunks)
    {
        var embedding = await embeddingGen.GenerateAsync(chunk.Content);
        chunk.Vector = embedding.Vector;
        await collection.UpsertAsync(chunk);
    }
    Console.WriteLine("✅ 文档向量化完成！\n");

    // 3.2 交互式语义检索
    while (true)
    {
        Console.Write("🔍 请输入查询 (输入 'exit' 退出): ");
        var query = Console.ReadLine();
        if (string.IsNullOrWhiteSpace(query) || query.ToLower() == "exit") break;

        var queryEmbedding = await embeddingGen.GenerateAsync(query);
        var results = collection.VectorizedSearchAsync(queryEmbedding.Vector, new() { Top = 3 });

        Console.WriteLine("📄 检索结果:");
        await foreach (var result in results.Results)
        {
            Console.WriteLine($"   [相似度: {result.Score:F4}] {result.Record.Content}");
        }
        Console.WriteLine();
    }
}

// ================= 4. 启动 =================
await RunRagPipeline();
```
