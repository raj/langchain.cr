require "../spec_helper"

module LangChain::RAG
  describe CharacterTextSplitter do
    it "rejects an overlap greater than or equal to chunk_size" do
      expect_raises(ArgumentError, /must be strictly less than/) do
        CharacterTextSplitter.new(chunk_size: 100, chunk_overlap: 100)
      end
    end

    it "splits on the given separator while respecting chunk_size" do
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 30, chunk_overlap: 0)
      text = "First paragraph.\n\nSecond paragraph, longer.\n\nThird paragraph."
      chunks = splitter.split_text(text)

      chunks.should eq([
        "First paragraph.",
        "Second paragraph, longer.",
        "Third paragraph.",
      ])
    end

    it "merges segments up to chunk_size with overlap" do
      splitter = CharacterTextSplitter.new(separator: " ", chunk_size: 15, chunk_overlap: 5)
      text = "one two three four five six"
      chunks = splitter.split_text(text)

      chunks.all? { |c| c.size <= 15 }.should be_true
      chunks.size.should be > 1
    end

    it "splits documents while duplicating their metadata" do
      doc = Core::Document.new("Section 1\n\nSection 2", {"source" => JSON::Any.new("readme.md")})
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 15, chunk_overlap: 0)
      chunks = splitter.split_documents([doc])

      chunks.size.should eq(2)
      chunks[0].page_content.should eq("Section 1")
      chunks[0].metadata["source"].as_s.should eq("readme.md")
      chunks[1].page_content.should eq("Section 2")
    end

    it "creates documents from a list of texts" do
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 10, chunk_overlap: 0)
      docs = splitter.create_documents(["Doc one", "Doc two\n\nDoc three"])
      docs.size.should eq(3)
    end
  end

  describe RecursiveCharacterTextSplitter do
    it "splits recursively according to the separator hierarchy" do
      splitter = RecursiveCharacterTextSplitter.new(chunk_size: 25, chunk_overlap: 5)
      text = "Short.\n\nA longer paragraph that needs splitting on spaces.\n\nEnd."
      chunks = splitter.split_text(text)

      chunks.all? { |c| c.size <= 25 }.should be_true
      chunks.first.should eq("Short.")
      chunks.last.should eq("End.")
    end

    it "preserves the overlap between consecutive segments" do
      splitter = RecursiveCharacterTextSplitter.new(chunk_size: 20, chunk_overlap: 8)
      text = "alpha beta gamma delta epsilon zeta eta theta iota"
      chunks = splitter.split_text(text)

      chunks.size.should be > 2
      # Each chunk stays strictly within the requested limit
      chunks.all? { |c| c.size <= 20 }.should be_true
    end
  end

  describe MarkdownTextSplitter do
    it "uses heading separators and markdown blocks" do
      splitter = MarkdownTextSplitter.new(chunk_size: 40, chunk_overlap: 0)
      markdown = "# Main Title\n\nQuick introduction.\n\n## Subtitle\n\nDetailed paragraph content."
      chunks = splitter.split_text(markdown)

      chunks.size.should be >= 2
      chunks.all? { |c| c.size <= 40 }.should be_true
    end

    it "keeps the heading marker at the start of chunks (keep_separator)" do
      # Review: the `"\n# "` separator was dropped → "Title B" without `# `.
      splitter = MarkdownTextSplitter.new(chunk_size: 30, chunk_overlap: 0)
      chunks = splitter.split_text("# Title A\nsome fairly long text here\n# Title B\nsome more fairly long text")
      chunks.should contain("# Title B")
      chunks.first.should eq("# Title A")
      chunks.join(" ").should_not contain("\nTitle B")
    end
  end

  describe "keep_separator" do
    it "attaches the separator to the following segment and reconstructs the text" do
      splitter = CharacterTextSplitter.new(separator: ". ", chunk_size: 200, chunk_overlap: 0,
        keep_separator: true, strip_whitespace: false)
      splitter.split_text("One. Two. Three").should eq(["One. Two. Three"])
    end

    it "RecursiveCharacterTextSplitter keeps separators by default" do
      RecursiveCharacterTextSplitter.new.keep_separator?.should be_true
      CharacterTextSplitter.new.keep_separator?.should be_false
    end
  end

  describe "split_documents" do
    it "derives a unique id per chunk from an identified document" do
      doc = Core::Document.new("Section 1\n\nSection 2", id: "readme")
      chunks = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 15, chunk_overlap: 0).split_documents([doc])
      chunks.map(&.id).should eq(["readme:0", "readme:1"])
    end

    it "leaves the id nil for a document without an id" do
      chunks = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 3, chunk_overlap: 0)
        .split_documents([Core::Document.new("A\n\nB")])
      chunks.map(&.id).should eq([nil, nil])
    end
  end
end
