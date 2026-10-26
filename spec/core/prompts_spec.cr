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
