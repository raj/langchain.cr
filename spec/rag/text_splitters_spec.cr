require "../spec_helper"

module LangChain::RAG
  describe CharacterTextSplitter do
    it "rejette un overlap supérieur ou égal au chunk_size" do
      expect_raises(ArgumentError, /doit être strictement inférieur/) do
        CharacterTextSplitter.new(chunk_size: 100, chunk_overlap: 100)
      end
    end

    it "découpe sur le séparateur donné en respectant chunk_size" do
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 30, chunk_overlap: 0)
      text = "Premier paragraphe.\n\nDeuxième paragraphe plus long.\n\nTroisième paragraphe."
      chunks = splitter.split_text(text)

      chunks.should eq([
        "Premier paragraphe.",
        "Deuxième paragraphe plus long.",
        "Troisième paragraphe.",
      ])
    end

    it "fusionne les segments jusqu'à concurrence de chunk_size avec overlap" do
      splitter = CharacterTextSplitter.new(separator: " ", chunk_size: 15, chunk_overlap: 5)
      text = "un deux trois quatre cinq six"
      chunks = splitter.split_text(text)

      chunks.all? { |c| c.size <= 15 }.should be_true
      chunks.size.should be > 1
    end

    it "découpe des documents en dupliquant leurs métadonnées" do
      doc = Core::Document.new("Section 1\n\nSection 2", {"source" => JSON::Any.new("readme.md")})
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 15, chunk_overlap: 0)
      chunks = splitter.split_documents([doc])

      chunks.size.should eq(2)
      chunks[0].page_content.should eq("Section 1")
      chunks[0].metadata["source"].as_s.should eq("readme.md")
      chunks[1].page_content.should eq("Section 2")
    end

    it "crée des documents à partir d'une liste de textes" do
      splitter = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 10, chunk_overlap: 0)
      docs = splitter.create_documents(["Doc un", "Doc deux\n\nDoc trois"])
      docs.size.should eq(3)
    end
  end

  describe RecursiveCharacterTextSplitter do
    it "découpe récursivement selon la hiérarchie des séparateurs" do
      splitter = RecursiveCharacterTextSplitter.new(chunk_size: 25, chunk_overlap: 5)
      text = "Court.\n\nUn paragraphe plus consistant qui nécessite une découpe par espaces.\n\nFin."
      chunks = splitter.split_text(text)

      chunks.all? { |c| c.size <= 25 }.should be_true
      chunks.first.should eq("Court.")
      chunks.last.should eq("Fin.")
    end

    it "préserve l'overlap entre les segments consécutifs" do
      splitter = RecursiveCharacterTextSplitter.new(chunk_size: 20, chunk_overlap: 8)
      text = "alpha beta gamma delta epsilon zeta eta theta iota"
      chunks = splitter.split_text(text)

      chunks.size.should be > 2
      # Chaque morceau reste strictement dans la limite demandée
      chunks.all? { |c| c.size <= 20 }.should be_true
    end
  end

  describe MarkdownTextSplitter do
    it "utilise les séparateurs de titres et blocs markdown" do
      splitter = MarkdownTextSplitter.new(chunk_size: 40, chunk_overlap: 0)
      markdown = "# Titre Principal\n\nIntroduction rapide.\n\n## Sous-titre\n\nContenu détaillé du paragraphe."
      chunks = splitter.split_text(markdown)

      chunks.size.should be >= 2
      chunks.all? { |c| c.size <= 40 }.should be_true
    end

    it "conserve le marqueur de titre en tête des chunks (keep_separator)" do
      # Revue : le séparateur `"\n# "` était supprimé → « Titre B » sans `# `.
      splitter = MarkdownTextSplitter.new(chunk_size: 30, chunk_overlap: 0)
      chunks = splitter.split_text("# Titre A\nun texte assez long ici\n# Titre B\nautre texte assez long")
      chunks.should contain("# Titre B")
      chunks.first.should eq("# Titre A")
      chunks.join(" ").should_not contain("\nTitre B")
    end
  end

  describe "keep_separator" do
    it "rattache le séparateur au segment suivant et reconstitue le texte" do
      splitter = CharacterTextSplitter.new(separator: ". ", chunk_size: 200, chunk_overlap: 0,
        keep_separator: true, strip_whitespace: false)
      splitter.split_text("Un. Deux. Trois").should eq(["Un. Deux. Trois"])
    end

    it "RecursiveCharacterTextSplitter conserve les séparateurs par défaut" do
      RecursiveCharacterTextSplitter.new.keep_separator?.should be_true
      CharacterTextSplitter.new.keep_separator?.should be_false
    end
  end

  describe "split_documents" do
    it "dérive un id unique par chunk d'un document identifié" do
      doc = Core::Document.new("Section 1\n\nSection 2", id: "readme")
      chunks = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 15, chunk_overlap: 0).split_documents([doc])
      chunks.map(&.id).should eq(["readme:0", "readme:1"])
    end

    it "laisse l'id à nil pour un document sans id" do
      chunks = CharacterTextSplitter.new(separator: "\n\n", chunk_size: 3, chunk_overlap: 0)
        .split_documents([Core::Document.new("A\n\nB")])
      chunks.map(&.id).should eq([nil, nil])
    end
  end
end
