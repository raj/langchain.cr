require "../spec_helper"

describe LangChain::Core::PromptTemplate do
  it "extracts template variables" do
    t = LangChain::Core::PromptTemplate.from_template("Hello {name}, you are {age} years old")
    t.input_variables.should contain("name")
    t.input_variables.should contain("age")
    t.input_variables.size.should eq(2)
  end

  it "substitutes variables" do
    t = LangChain::Core::PromptTemplate.from_template("Hello {name} !")
    t.format({"name" => "Raj"}).should eq("Hello Raj !")
  end

  it "raises a clear exception if a declared variable is missing" do
    t = LangChain::Core::PromptTemplate.from_template("{a} and {b}")
    expect_raises(ArgumentError, /Missing prompt variables: b/) do
      t.format({"a" => "x"})
    end
  end

  it "does not re-inject value contents (single pass)" do
    t = LangChain::Core::PromptTemplate.from_template("{a} and {b}")
    t.format({"a" => "{b}", "b" => "SECRET"}).should eq("{b} and SECRET")
  end

  it "leaves literal braces that are not substituted variables" do
    t = LangChain::Core::PromptTemplate.from_template("{a}: {literally}")
    t.format({"a" => "x", "literally" => "{not_a_variable}"}).should eq("x: {not_a_variable}")
  end

  it "escapes literal braces with {{ and }}" do
    t = LangChain::Core::PromptTemplate.from_template(%(Reply in JSON: {{"city": "{city}"}}))
    t.input_variables.should eq(Set{"city"})
    t.format({"city" => "Paris"}).should eq(%(Reply in JSON: {"city": "Paris"}))
  end

  it "{{var}} is the literal text {var}, not a variable" do
    t = LangChain::Core::PromptTemplate.from_template("{{name}} vs {name}")
    t.input_variables.should eq(Set{"name"})
    t.format({"name" => "Raj"}).should eq("{name} vs Raj")
  end

  it "is a Runnable(Hash, PromptValue)" do
    t = LangChain::Core::PromptTemplate.from_template("Hello {name}")
    value = t.invoke({"name" => "world"})
    value.should be_a(LangChain::Core::StringPromptValue)
    value.to_string.should eq("Hello world")
    value.to_messages.size.should eq(1)
  end
end

describe LangChain::Core::ChatPromptTemplate do
  it "renders a multi-role template" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "You are {role}."},
      {LangChain::Core::MessageRole::User, "{question}"},
    ])
    value = t.invoke({"role" => "a translator", "question" => "How are you?"})
    value.should be_a(LangChain::Core::ChatPromptValue)
    messages = value.to_messages
    messages.size.should eq(2)
    messages[0].should be_a(LangChain::Core::SystemMessage)
    messages[0].content.should eq("You are a translator.")
    messages[1].should be_a(LangChain::Core::HumanMessage)
    messages[1].content.should eq("How are you?")
  end

  it "supports parameterized assistant messages" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::Assistant, "Reminder: {fact}"},
    ])
    t.invoke({"fact" => "42"}).to_messages.first.should be_a(LangChain::Core::AIMessage)
  end

  it "explicitly rejects the Tool role" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::Tool, "{x}"},
    ])
    expect_raises(ArgumentError, /Tool role/) do
      t.invoke({"x" => "y"})
    end
  end

  it "aggregates variables from all messages" do
    t = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "{a}"},
      {LangChain::Core::MessageRole::User, "{b}"},
    ])
    t.input_variables.should eq(Set{"a", "b"})
  end

  describe "MessagesPlaceholder" do
    history = [
      LangChain::Core::HumanMessage.new("My name is Raj").as(LangChain::Core::Message),
      LangChain::Core::AIMessage.new("Nice to meet you, Raj").as(LangChain::Core::Message),
    ]

    template = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "You are {role}."},
      LangChain::Core::MessagesPlaceholder.new("history"),
      {LangChain::Core::MessageRole::User, "{question}"},
    ])

    it "inserts the messages passed to format_messages in place of the placeholder" do
      msgs = template.format_messages({"role" => "helpful", "question" => "My name?"},
        {"history" => history})
      msgs.map(&.content).should eq(["You are helpful.", "My name is Raj", "Nice to meet you, Raj", "My name?"])
      msgs[2].should be_a(LangChain::Core::AIMessage)
      template.input_variables.should eq(Set{"role", "question"})
      template.message_variables.should eq(["history"])
    end

    it "with_history: bound memory is re-read on EVERY render (LCEL contract unchanged)" do
      memory = LangChain::Memory::InMemoryChatHistory.new
      bound = template.with_history("history", memory)
      input = {"role" => "helpful", "question" => "q"}

      bound.invoke(input).to_messages.size.should eq(2)
      memory.add_user_message("hi")
      bound.invoke(input).to_messages.map(&.content).should eq(["You are helpful.", "hi", "q"])
    end

    it "with_messages returns a copy (the original template stays unbound)" do
      template.with_messages("history") { history }
      expect_raises(ArgumentError, /Messages placeholder 'history' without a source/) do
        template.invoke({"role" => "x", "question" => "y"})
      end
    end

    it "optional placeholder: renders empty without a source" do
      t = LangChain::Core::ChatPromptTemplate.from_messages([
        LangChain::Core::MessagesPlaceholder.new("history", optional: true),
        {LangChain::Core::MessageRole::User, "{q}"},
      ])
      t.invoke({"q" => "x"}).to_messages.map(&.content).should eq(["x"])
    end

    it "rejects binding a nonexistent placeholder" do
      expect_raises(ArgumentError, /No MessagesPlaceholder named 'other'/) do
        template.with_messages("other") { history }
      end
    end
  end
end

describe LangChain::Core::ChatPromptValue do
  it "renders as readable text" do
    msgs = [LangChain::Core::SystemMessage.new("sys"), LangChain::Core::HumanMessage.new("hey")]
    value = LangChain::Core::ChatPromptValue.new(msgs)
    value.to_string.should contain("system: sys")
    value.to_string.should contain("user: hey")
    value.to_messages.should eq(msgs)
  end
end
