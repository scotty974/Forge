pub struct EpochInfo {
    pub epoch:usize,
    pub loss:f32
}


pub enum Control{
    Continue, 
    Stop
}