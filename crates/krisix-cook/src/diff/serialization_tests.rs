use super::*;
use crate::CookedBundle;
use serde::{
    Serialize, Serializer,
    de::value::Error,
    ser::{Impossible, SerializeStruct},
};

// Check the public data model without a format-specific dependency.
#[derive(Debug, PartialEq)]
enum Shape {
    Struct(&'static str, Vec<&'static str>),
    Variant(&'static str),
    Bytes(Vec<u8>),
    Text(String),
    Map(Vec<(&'static str, Shape)>),
    Seq(Vec<Shape>),
}

struct Probe;
struct Fields(
    &'static str,
    usize,
    Vec<&'static str>,
    Vec<(&'static str, Shape)>,
);
impl SerializeStruct for Fields {
    type Ok = Shape;
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Error> {
        if matches!(self.0, "CookDiagnostic" | "CookDiagnostics") {
            self.3.push((key, value.serialize(Probe)?));
        }
        self.2.push(key);
        Ok(())
    }
    fn end(self) -> Result<Shape, Error> {
        assert_eq!(self.1, self.2.len());
        if self.3.is_empty() {
            Ok(Shape::Struct(self.0, self.2))
        } else {
            Ok(Shape::Map(self.3))
        }
    }
}

macro_rules! unsupported {
        ($($name:ident ($($arg:ty),*) -> $result:ty; )*) => {$(
            fn $name(self, $(_: $arg),*) -> Result<$result, Error> { panic!(stringify!($name)) }
        )*};
    }
type Unsupported = Impossible<Shape, Error>;
impl Serializer for Probe {
    type Ok = Shape;
    type Error = Error;
    type SerializeStruct = Fields;
    type SerializeSeq = Items;
    type SerializeTuple = Unsupported;
    type SerializeTupleStruct = Unsupported;
    type SerializeTupleVariant = Unsupported;
    type SerializeMap = Unsupported;
    type SerializeStructVariant = Unsupported;
    fn serialize_struct(self, name: &'static str, n: usize) -> Result<Fields, Error> {
        Ok(Fields(name, n, Vec::new(), Vec::new()))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Items, Error> {
        Ok(Items(Vec::new()))
    }
    fn serialize_str(self, value: &str) -> Result<Shape, Error> {
        Ok(Shape::Text(value.into()))
    }
    fn serialize_bytes(self, bytes: &[u8]) -> Result<Shape, Error> {
        Ok(Shape::Bytes(bytes.to_vec()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
    ) -> Result<Shape, Error> {
        Ok(Shape::Variant(name))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Shape, Error> {
        panic!()
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<Shape, Error> {
        panic!()
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<Shape, Error> {
        panic!()
    }
    unsupported! {
        serialize_bool(bool) -> Shape; serialize_char(char) -> Shape;
        serialize_i8(i8) -> Shape; serialize_i16(i16) -> Shape; serialize_i32(i32) -> Shape; serialize_i64(i64) -> Shape;
        serialize_u8(u8) -> Shape; serialize_u16(u16) -> Shape; serialize_u32(u32) -> Shape; serialize_u64(u64) -> Shape;
        serialize_f32(f32) -> Shape; serialize_f64(f64) -> Shape;
        serialize_unit() -> Shape; serialize_unit_struct(&'static str) -> Shape; serialize_none() -> Shape;
         serialize_tuple(usize) -> Unsupported;
        serialize_map(Option<usize>) -> Unsupported; serialize_tuple_struct(&'static str, usize) -> Unsupported;
        serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Unsupported;
        serialize_struct_variant(&'static str, u32, &'static str, usize) -> Unsupported;
    }
}

#[test]
fn reports_and_assets_serialize_with_stable_field_names() {
    use alloc::vec;
    let field = FieldDiff {
        path: "scope".into(),
        left: "0".into(),
        right: "1".into(),
    };
    assert_eq!(
        field.serialize(Probe).unwrap(),
        Shape::Struct("FieldDiff", vec!["path", "left", "right"])
    );
    let section = SectionDiff {
        section: "CORE",
        comparison: SectionComparison::Structural,
        identical: false,
        left_len: 1,
        right_len: 1,
        diffs: vec![field],
        truncated_count: 0,
    };
    assert_eq!(
        section.comparison.serialize(Probe).unwrap(),
        Shape::Variant("Structural")
    );
    assert_eq!(
        section.serialize(Probe).unwrap(),
        Shape::Struct(
            "SectionDiff",
            vec![
                "section",
                "comparison",
                "identical",
                "left_len",
                "right_len",
                "diffs",
                "truncated_count"
            ]
        )
    );
    let report = CheckpointDiff {
        identical: false,
        sections: vec![section],
    };
    assert_eq!(
        report.serialize(Probe).unwrap(),
        Shape::Struct("CheckpointDiff", vec!["identical", "sections"])
    );
    assert_eq!(
        CookedBundle(vec![1, 2]).serialize(Probe).unwrap(),
        Shape::Bytes(vec![1, 2])
    );
    assert_eq!(
        DebugSymbolTable::default().serialize(Probe).unwrap(),
        Shape::Struct(
            "DebugSymbolTable",
            vec![
                "scopes",
                "actions",
                "quota_pools",
                "transient_slots",
                "persistent_slots",
                "inputs"
            ]
        )
    );
}

struct Items(Vec<Shape>);
impl serde::ser::SerializeSeq for Items {
    type Ok = Shape;
    type Error = Error;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
        self.0.push(value.serialize(Probe)?);
        Ok(())
    }
    fn end(self) -> Result<Shape, Error> {
        Ok(Shape::Seq(self.0))
    }
}
impl<'de> serde::de::IntoDeserializer<'de, Error> for Shape {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}
impl<'de> serde::Deserializer<'de> for Shape {
    type Error = Error;
    fn deserialize_any<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        use serde::de::value::{MapDeserializer, SeqDeserializer};
        match self {
            Self::Text(text) => v.visit_string(text),
            Self::Map(fields) => v.visit_map(MapDeserializer::new(fields.into_iter())),
            Self::Seq(items) => v.visit_seq(SeqDeserializer::new(items.into_iter())),
            Self::Bytes(bytes) => v.visit_byte_buf(bytes),
            _ => panic!("probe only recorded field names"),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

#[test]
fn bundle_and_diagnostics_roundtrip() {
    use crate::prelude::{BrainBuilder, CookDiagnostic, CookDiagnostics};
    use serde::Deserialize;
    let bundle = CookedBundle(alloc::vec![0, 1, 255]);
    assert_eq!(
        CookedBundle::deserialize(bundle.serialize(Probe).unwrap()).unwrap(),
        bundle
    );
    let report = BrainBuilder::new(0, 0).diagnose();
    let entry = &report.entries()[0];
    assert_eq!(
        &CookDiagnostic::deserialize(entry.serialize(Probe).unwrap()).unwrap(),
        entry
    );
    assert_eq!(
        CookDiagnostics::deserialize(report.serialize(Probe).unwrap()).unwrap(),
        report
    );
}
