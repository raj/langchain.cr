require "benchmark"
require "../src/langchain"

# Modèle factice rapide pour benchmarker l'overhead du framework
class BenchmarkEchoModel < LangChain::Core::BaseChatModel
  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new(input.to_string)
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    chunk = LangChain::Core::AIMessageChunk.new("echo")
    yield chunk
    LangChain::Core::AIMessage.new("echo")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

puts "=========================================================="
puts "  Benchmarks langchain.cr — Performance & Overhead LCEL"
puts "=========================================================="

# 1. Overhead LCEL vs Appel Direct
puts "\n--- 1. LCEL vs Direct Calls (Appels par seconde) ---"
prompt = LangChain::Core::PromptTemplate.from_template("Question: {q}")
model = BenchmarkEchoModel.new
parser = LangChain::Core::StringOutputParser.new
chain = prompt | model | parser
input = {"q" => "test"}

Benchmark.ips do |x|
  x.report("Appel direct (manuel)") do
    formatted = prompt.invoke(input)
    ai = model.invoke(formatted)
    parser.invoke(ai)
  end

  x.report("Chaîne LCEL (pipe)") do
    chain.invoke(input)
  end
end

# 2. Débit de Batch Concurrente
puts "\n--- 2. Débit de Batch LCEL (concurrence = 5) ---"
batch_inputs = (1..50).map { |i| {"q" => "item_#{i}"} }
config = LangChain::Core::RunnableConfig.new(max_concurrency: 5)
t0 = Time.monotonic
results = chain.batch(batch_inputs, config: config)
elapsed = Time.monotonic - t0
rate = batch_inputs.size / elapsed.to_f
puts "50 requêtes traitées en #{(elapsed.to_f * 1000).round(2)} ms (#{rate.round(1)} msg/s à concurrence 5)"

# 3. Similarité Cosinus
puts "\n--- 3. Similarité Cosinus Vectorielle ---"
vec_a = (1..1536).map(&.to_f64)
vec_b = (1..1536).map { |i| (i * 2).to_f64 }

Benchmark.ips do |x|
  x.report("Cosine Sim (1536 dim)") do
    LangChain::RAG::MathUtils.cosine_similarity(vec_a, vec_b)
  end
end

# 4. Text Splitting
puts "\n--- 4. Découpage Récursif de Texte ---"
sample_text = "LangChain en Crystal offre d'excellentes performances.\n\n" * 100
splitter = LangChain::RAG::RecursiveCharacterTextSplitter.new(chunk_size: 200, chunk_overlap: 40)

Benchmark.ips do |x|
  x.report("Recursive Splitter (~5.5 KB)") do
    splitter.split_text(sample_text)
  end
end
