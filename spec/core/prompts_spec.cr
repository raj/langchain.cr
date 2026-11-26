require "../spec_helper"

describe LangChain::Core::PromptTemplate do
  it "extrait les variables du template" do
    t = LangChain::Core::PromptTemplate.from_template("Bonjour {nom}, tu as {age} ans")
    t.input_variables.should contain("nom")
    t.input_variables.should contain("age")
    t.input_variables.size.should eq(2)
  end

  it "substitue les variables" do
    t = LangChain::Core::PromptTemplate.from_template("Bonjour {nom} !")
    t.format({"nom" => "Raj"}).should eq("Bonjour Raj !")
  end

  it "lève une exception claire si une variable déclarée est absente" do
    t = LangChain::Core::PromptTemplate.from_template("{a} et {b}")
    expect_raises(ArgumentError, /Missing prompt variables: b/) do
      t.format({"a" => "x"})
    end
  end

  it "ne ré-injecte pas le contenu des valeurs (passe unique)" do
    t = LangChain::Core::PromptTemplate.from_template("{a} et {b}")
    t.format({"a" => "{b}", "b" => "SECRET"}).should eq("{b} et SECRET")
  end

  it "laisse littérales les accolades qui ne sont pas des variables substituées" do
    t = LangChain::Core::PromptTemplate.from_template("{a} : {literalement}")
    t.format({"a" => "x", "literalement" => "{pas_une_variable}"}).should eq("x : {pas_une_variable}")
  end

  it "échappe les accolades littérales avec {{ et }}" do
    t = LangChain::Core::PromptTemplate.from_template(%(Réponds en JSON : {{"ville": "{ville}"}}))
    t.input_variables.should eq(Set{"ville"})
    t.format({"ville" => "Paris"}).should eq(%(Réponds en JSON : {"ville": "Paris"}))
  end

  it "{{var}} est le texte littéral {var}, pas une variable" do
    t = LangChain::Core::PromptTemplate.from_template("{{nom}} vs {nom}")
    t.input_variables.should eq(Set{"nom"})
    t.format({"nom" => "Raj"}).should eq("{nom} vs Raj")
  end

  it "est un Runnable(Hash, PromptValue)" do
    t = LangChain::Core::PromptTemplate.from_template("Hello {name}")
    value = t.invoke({"name" => "world"})
    value.should be_a(LangChain::Core::StringPromptValue)
    value.to_string.should eq("Hello world")
    value.to_messages.size.should eq(1)
  end
end

describe LangChain::Core::ChatPromptTemplate do
  it "rend un gabarit multi-rôles" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "Tu es {role}."},
      {LangChain::Core::MessageRole::User, "{question}"},
    ])
    value = t.invoke({"role" => "un traducteur", "question" => "Comment vas-tu ?"})
    value.should be_a(LangChain::Core::ChatPromptValue)
    messages = value.to_messages
    messages.size.should eq(2)
    messages[0].should be_a(LangChain::Core::SystemMessage)
    messages[0].content.should eq("Tu es un traducteur.")
    messages[1].should be_a(LangChain::Core::HumanMessage)
    messages[1].content.should eq("Comment vas-tu ?")
  end

  it "supporte les messages assistant paramétrés" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::Assistant, "Rappel : {fait}"},
    ])
    t.invoke({"fait" => "42"}).to_messages.first.should be_a(LangChain::Core::AIMessage)
  end

  it "rejette le rôle Tool explicitement" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::Tool, "{x}"},
    ])
    expect_raises(ArgumentError, /rôle Tool/) do
      t.invoke({"x" => "y"})
    end
  end

  it "agrège les variables de tous les messages" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "{a}"},
      {LangChain::Core::MessageRole::User, "{b}"},
    ])
    t.input_variables.should eq(Set{"a", "b"})
  end

  describe "MessagesPlaceholder" do
    history = [
      LangChain::Core::HumanMessage.new("Je m'appelle Raj").as(LangChain::Core::Message),
      LangChain::Core::AIMessage.new("Enchanté Raj").as(LangChain::Core::Message),
    ]

    template = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "Tu es {role}."},
      LangChain::Core::MessagesPlaceholder.new("history"),
      {LangChain::Core::MessageRole::User, "{question}"},
    ])

    it "insère les messages fournis à format_messages à la place du placeholder" do
      msgs = template.format_messages({"role" => "utile", "question" => "Mon nom ?"},
        {"history" => history})
      msgs.map(&.content).should eq(["Tu es utile.", "Je m'appelle Raj", "Enchanté Raj", "Mon nom ?"])
      msgs[2].should be_a(LangChain::Core::AIMessage)
      template.input_variables.should eq(Set{"role", "question"})
      template.message_variables.should eq(["history"])
    end

    it "with_history : la mémoire liée est relue à CHAQUE rendu (contrat LCEL inchangé)" do
      memory = LangChain::Memory::InMemoryChatHistory.new
      bound = template.with_history("history", memory)
      input = {"role" => "utile", "question" => "q"}

      bound.invoke(input).to_messages.size.should eq(2)
      memory.add_user_message("salut")
      bound.invoke(input).to_messages.map(&.content).should eq(["Tu es utile.", "salut", "q"])
    end

    it "with_messages retourne une copie (le gabarit d'origine reste non lié)" do
      template.with_messages("history") { history }
      expect_raises(ArgumentError, /Placeholder de messages 'history' sans source/) do
        template.invoke({"role" => "x", "question" => "y"})
      end
    end

    it "placeholder optionnel : rendu vide sans source" do
      t = LangChain::Core::ChatPromptTemplate.from_messages([
        LangChain::Core::MessagesPlaceholder.new("history", optional: true),
        {LangChain::Core::MessageRole::User, "{q}"},
      ])
      t.invoke({"q" => "x"}).to_messages.map(&.content).should eq(["x"])
    end

    it "rejette la liaison d'un placeholder inexistant" do
      expect_raises(ArgumentError, /Aucun MessagesPlaceholder nommé 'autre'/) do
        template.with_messages("autre") { history }
      end
    end
  end
end

describe LangChain::Core::ChatPromptValue do
  it "se rend en texte lisible" do
    msgs = [LangChain::Core::SystemMessage.new("sys"), LangChain::Core::HumanMessage.new("coucou")]
    value = LangChain::Core::ChatPromptValue.new(msgs)
    value.to_string.should contain("system: sys")
    value.to_string.should contain("user: coucou")
    value.to_messages.should eq(msgs)
  end
end
