require "./spec_helper"

describe Langchain do
  it "has a version number" do
    Langchain::VERSION.should_not be_nil
    Langchain::VERSION.should eq("0.1.0")
  end
end
