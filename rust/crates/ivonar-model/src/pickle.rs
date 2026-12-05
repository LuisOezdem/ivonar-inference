use anyhow::{anyhow, bail, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U8,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
    Bool,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 | DType::Bool => 1,
            DType::I16 | DType::F16 | DType::BF16 => 2,
            DType::I32 | DType::F32 => 4,
            DType::I64 | DType::F64 => 8,
        }
    }

    fn from_storage(name: &str) -> Result<Self> {
        Ok(match name {
            "ByteStorage" => DType::U8,
            "CharStorage" => DType::I8,
            "ShortStorage" => DType::I16,
            "IntStorage" => DType::I32,
            "LongStorage" => DType::I64,
            "HalfStorage" => DType::F16,
            "BFloat16Storage" => DType::BF16,
            "FloatStorage" => DType::F32,
            "DoubleStorage" => DType::F64,
            "BoolStorage" => DType::Bool,
            other => bail!("unsupported storage type {other}"),
        })
    }
}

#[derive(Clone, Debug)]
pub struct TensorRef {
    pub key: String,
    pub dtype: DType,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Global(String, String),
    Storage(String, DType),
    Tensor(TensorRef),
    Object(String, String, Vec<Value>),
    Mark,
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(value) => Some(*value),
            Value::Bool(value) => Some(*value as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(value) => Some(*value),
            Value::Int(value) => Some(*value as f64),
            _ => None,
        }
    }

    pub fn items(&self) -> Option<Vec<(Value, Value)>> {
        match self {
            Value::Dict(items) => Some(items.borrow().clone()),
            _ => None,
        }
    }

    pub fn elements(&self) -> Option<Vec<Value>> {
        match self {
            Value::List(items) => Some(items.borrow().clone()),
            Value::Tuple(items) => Some(items.clone()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        match self {
            Value::Dict(items) => items
                .borrow()
                .iter()
                .find(|(name, _)| name.as_str() == Some(key))
                .map(|(_, value)| value.clone()),
            _ => None,
        }
    }
}

fn usizes(value: &Value) -> Result<Vec<usize>> {
    value
        .elements()
        .ok_or_else(|| anyhow!("expected a tuple of sizes"))?
        .iter()
        .map(|item| item.as_i64().map(|v| v as usize).ok_or_else(|| anyhow!("expected an integer size")))
        .collect()
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(count).ok_or_else(|| anyhow!("pickle overflow"))?;
        if end > self.data.len() {
            bail!("pickle ends early");
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.data[start..self.pos])?.to_string();
        self.pos += 1;
        Ok(text)
    }
}

fn reduce(callable: Value, args: Value) -> Result<Value> {
    let Value::Global(module, name) = callable else {
        bail!("REDUCE on a non-global callable");
    };
    let args = args.elements().unwrap_or_default();
    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => {
            let mut items = Vec::new();
            if let Some(first) = args.first() {
                for pair in first.elements().unwrap_or_default() {
                    let parts = pair.elements().unwrap_or_default();
                    if parts.len() == 2 {
                        items.push((parts[0].clone(), parts[1].clone()));
                    }
                }
            }
            Ok(Value::Dict(Rc::new(RefCell::new(items))))
        }
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            if args.len() < 4 {
                bail!("_rebuild_tensor_v2 needs at least four arguments");
            }
            let Value::Storage(key, dtype) = &args[0] else {
                bail!("tensor without storage");
            };
            Ok(Value::Tensor(TensorRef {
                key: key.clone(),
                dtype: *dtype,
                offset: args[1].as_i64().ok_or_else(|| anyhow!("tensor offset"))? as usize,
                shape: usizes(&args[2])?,
                stride: usizes(&args[3])?,
            }))
        }
        _ => Ok(Value::Object(module, name, args)),
    }
}

fn persistent(pid: Value) -> Result<Value> {
    let parts = pid.elements().ok_or_else(|| anyhow!("persistent id is not a tuple"))?;
    if parts.len() < 3 || parts[0].as_str() != Some("storage") {
        bail!("unsupported persistent id");
    }
    let dtype = match &parts[1] {
        Value::Global(_, name) => DType::from_storage(name)?,
        _ => bail!("storage type is not a global"),
    };
    let key = parts[2].as_str().ok_or_else(|| anyhow!("storage key"))?.to_string();
    Ok(Value::Storage(key, dtype))
}

fn pop_mark(stack: &mut Vec<Value>) -> Result<Vec<Value>> {
    let position = stack
        .iter()
        .rposition(|value| matches!(value, Value::Mark))
        .ok_or_else(|| anyhow!("pickle MARK missing"))?;
    let items = stack.split_off(position + 1);
    stack.pop();
    Ok(items)
}

fn pop(stack: &mut Vec<Value>) -> Result<Value> {
    stack.pop().ok_or_else(|| anyhow!("pickle stack underflow"))
}

pub fn load(data: &[u8]) -> Result<Value> {
    let mut reader = Reader { data, pos: 0 };
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: HashMap<u32, Value> = HashMap::new();
    loop {
        let op = reader.byte()?;
        match op {
            0x80 => {
                reader.byte()?;
            }
            0x95 => {
                reader.take(8)?;
            }
            b'.' => return pop(&mut stack),
            b'(' => stack.push(Value::Mark),
            b'}' => stack.push(Value::Dict(Rc::new(RefCell::new(Vec::new())))),
            b']' => stack.push(Value::List(Rc::new(RefCell::new(Vec::new())))),
            b')' => stack.push(Value::Tuple(Vec::new())),
            b'N' => stack.push(Value::None),
            0x88 => stack.push(Value::Bool(true)),
            0x89 => stack.push(Value::Bool(false)),
            b'K' => {
                let value = reader.byte()? as i64;
                stack.push(Value::Int(value));
            }
            b'M' => {
                let value = reader.u16()? as i64;
                stack.push(Value::Int(value));
            }
            b'J' => {
                let value = reader.u32()? as i32 as i64;
                stack.push(Value::Int(value));
            }
            0x8a => {
                let count = reader.byte()? as usize;
                let bytes = reader.take(count)?;
                let mut value: i64 = 0;
                for (index, byte) in bytes.iter().enumerate().take(8) {
                    value |= (*byte as i64) << (8 * index);
                }
                if count > 0 && count < 8 && bytes[count - 1] & 0x80 != 0 {
                    value -= 1i64 << (8 * count);
                }
                stack.push(Value::Int(value));
            }
            b'G' => {
                let value = f64::from_be_bytes(reader.take(8)?.try_into()?);
                stack.push(Value::Float(value));
            }
            b'X' => {
                let count = reader.u32()? as usize;
                let text = std::str::from_utf8(reader.take(count)?)?.to_string();
                stack.push(Value::Str(text));
            }
            0x8c => {
                let count = reader.byte()? as usize;
                let text = std::str::from_utf8(reader.take(count)?)?.to_string();
                stack.push(Value::Str(text));
            }
            b'B' => {
                let count = reader.u32()? as usize;
                stack.push(Value::Bytes(reader.take(count)?.to_vec()));
            }
            b'C' => {
                let count = reader.byte()? as usize;
                stack.push(Value::Bytes(reader.take(count)?.to_vec()));
            }
            b'c' => {
                let module = reader.line()?;
                let name = reader.line()?;
                stack.push(Value::Global(module, name));
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                stack.push(Value::Global(
                    module.as_str().unwrap_or_default().to_string(),
                    name.as_str().unwrap_or_default().to_string(),
                ));
            }
            b'q' => {
                let key = reader.byte()? as u32;
                memo.insert(key, stack.last().cloned().ok_or_else(|| anyhow!("BINPUT on empty stack"))?);
            }
            b'r' => {
                let key = reader.u32()?;
                memo.insert(key, stack.last().cloned().ok_or_else(|| anyhow!("LONG_BINPUT on empty stack"))?);
            }
            0x94 => {
                let key = memo.len() as u32;
                memo.insert(key, stack.last().cloned().ok_or_else(|| anyhow!("MEMOIZE on empty stack"))?);
            }
            b'h' => {
                let key = reader.byte()? as u32;
                stack.push(memo.get(&key).cloned().ok_or_else(|| anyhow!("BINGET of unknown memo"))?);
            }
            b'j' => {
                let key = reader.u32()?;
                stack.push(memo.get(&key).cloned().ok_or_else(|| anyhow!("LONG_BINGET of unknown memo"))?);
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            }
            0x85 => {
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a]));
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Value::Tuple(vec![a, b, c]));
            }
            b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::List(Rc::new(RefCell::new(items))));
            }
            b'd' => {
                let items = pop_mark(&mut stack)?;
                let pairs = items.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].clone(), c[1].clone())).collect();
                stack.push(Value::Dict(Rc::new(RefCell::new(pairs))));
            }
            b'a' => {
                let item = pop(&mut stack)?;
                match stack.last() {
                    Some(Value::List(list)) => list.borrow_mut().push(item),
                    _ => bail!("APPEND without a list"),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Value::List(list)) => list.borrow_mut().extend(items),
                    _ => bail!("APPENDS without a list"),
                }
            }
            b's' => {
                let value = pop(&mut stack)?;
                let key = pop(&mut stack)?;
                match stack.last() {
                    Some(Value::Dict(dict)) => dict.borrow_mut().push((key, value)),
                    _ => bail!("SETITEM without a dict"),
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Value::Dict(dict)) => {
                        let mut dict = dict.borrow_mut();
                        for pair in items.chunks(2) {
                            if pair.len() == 2 {
                                dict.push((pair[0].clone(), pair[1].clone()));
                            }
                        }
                    }
                    _ => bail!("SETITEMS without a dict"),
                }
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(reduce(callable, args)?);
            }
            0x81 => {
                let args = pop(&mut stack)?;
                let class = pop(&mut stack)?;
                stack.push(reduce(class, args)?);
            }
            b'b' => {
                pop(&mut stack)?;
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                stack.push(persistent(pid)?);
            }
            other => bail!("unsupported pickle opcode 0x{other:02x} at byte {}", reader.pos - 1),
        }
    }
}
